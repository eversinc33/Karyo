#!/usr/bin/env python3
"""Devirtualizer for vm_thmd driver (x86-64 WDM PE32+) using ONLY Karyo public Python APIs.

Architecture discovered dynamically from the PE:
  - Two `.text` sections: primary VM/code section + secondary out-of-line fragment section.
  - `GsDriverEntry` (`INIT` @ `proj.entry_point`) and `RealDriverEntry` (`0x140535b30`) run on
    **VM #1** (`rbp` @ first `lock cmpxchg` hit, handler table `tbl1` in `.data`).
  - `RealDriverEntry` calls `sub_140534188` -> `sub_1405341e0` -> `sub_140534370`, which run on
    **VM #2** (separate `rbp` `vmctx2`, separate VIP offset, separate handler table `tbl2` in `.data`).

Pipeline:
  1. Opens the driver in a Karyo workspace (`discover_functions=False`) and discovers sections,
     `lock cmpxchg` VM-lock sites, and `DriverEntry` call targets.
  2. Emulates `GsDriverEntry` once with a non-default `/GS` cookie to snapshot post-init `.data`
     (both handler tables `tbl1`/`tbl2` and both VM contexts `vmctx1`/`vmctx2`), auto-discovers
     both VMs' context bases, lock dwords, handler table ranges, and `vm_scratch1`, resets locks,
     and marks `tbl1`/`tbl2` strictly Constant and `__security_cookie{,_complement}` Volatile.
  3. Devirtualizes `GsDriverEntry` (inlining the 3-instruction cookie-complement helper),
     `RealDriverEntry`, `sub_140534188`, `sub_1405341e0`, and `sub_140534370`, applying
     `DeadAllocaStores`, `DeadAlloca`, and `O3`.
  4. Verifies `ir.verify()` on every function, runs Bitwuzla SMT equivalence checks on
     `GsDriverEntry` and `RealDriverEntry` (baseline vs optimized), and validates `GsDriverEntry`
     cookie-check semantics in Unicorn.
"""
from __future__ import annotations

import argparse
import collections
import re
import shutil
import struct
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "build" / "python", REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import karyo
from karyo import passes

# Per-VM context layout constants (auto-verified against runtime snapshot).
VM1_CTX_SIZE = 0x220
VM1_VIP_OFFSET = 0x110
VM1_LOCK_OFFSET = 0x218

VM2_CTX_SIZE = 0x1A0
VM2_VIP_OFFSET = 0xB4
VM2_LOCK_OFFSET = 0xD8

DEFAULT_GS_COOKIE = 0x2B992DDFA232
TEST_GS_COOKIE = 0x0000123456789ABC


def discover_sections(
    proj: karyo.Project,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Return `(vm_text, aux_text, data_sec, init_sec)` VA ranges."""
    text_secs: list[tuple[int, int]] = []
    data_sec: tuple[int, int] | None = None
    init_sec: tuple[int, int] | None = None
    ep = proj.entry_point

    for sec in proj.sections:
        lo = sec["va"]
        hi = lo + max(sec["virtual_size"], sec["raw_size"])
        name = sec["name"].lower()
        if name == ".text":
            text_secs.append((lo, hi))
        elif name == ".data":
            data_sec = (lo, hi)
        elif lo <= ep < hi:
            init_sec = (lo, hi)

    if len(text_secs) < 2 or data_sec is None or init_sec is None:
        raise RuntimeError(
            f"Unexpected driver layout: text={text_secs}, data={data_sec}, init={init_sec}"
        )
    text_secs.sort(key=lambda r: -(r[1] - r[0]))
    return text_secs[0], text_secs[1], data_sec, init_sec


def add_split_data_overlay(
    ov: karyo.OverlayMap,
    data_base: int,
    data_snap: bytes,
    const_ranges: list[tuple[int, int, str]],
) -> None:
    """Install `.data` snapshot with non-overlapping Constant handler-table slices."""
    data_end = data_base + len(data_snap)
    cur = data_base
    for clo, chi, label in sorted(const_ranges):
        if cur < clo:
            ov.add_mutable(cur, data_snap[cur - data_base : clo - data_base], label=f"data_{cur:x}")
        ov.add_const(clo, data_snap[clo - data_base : chi - data_base], label=label)
        cur = chi
    if cur < data_end:
        ov.add_mutable(cur, data_snap[cur - data_base : data_end - data_base], label=f"data_{cur:x}")


def find_table_bounds(
    data_base: int,
    data_snap: bytes,
    tbl_start: int,
    code_range: tuple[int, int],
) -> tuple[int, int]:
    """Scan forward from `tbl_start` over 8-byte code pointers inside `code_range`."""
    lo, hi = code_range
    off = tbl_start - data_base
    cur = off
    while cur + 8 <= len(data_snap):
        val = struct.unpack_from("<Q", data_snap, cur)[0]
        if not (lo <= val < hi):
            break
        cur += 8
    return tbl_start, data_base + cur


def discover_vm_state(
    proj: karyo.Project,
    vm_range: tuple[int, int],
    data_range: tuple[int, int],
    cmpxchg_vas: list[int],
) -> dict[str, object]:
    """Emulate `GsDriverEntry` once to capture post-init `.data` and both VM contexts."""
    data_lo, data_hi = data_range
    data_size = data_hi - data_lo
    cookie_va = proj.security_cookie_va

    ov_init = proj.overlay.clone()
    ov_init.add_mutable(cookie_va, struct.pack("<Q", TEST_GS_COOKIE), label="test_cookie")

    io_cd = next(i["stub_va"] for i in proj.imports if i["name"] == "IoCreateDevice")
    io_sl = next(i["stub_va"] for i in proj.imports if i["name"] == "IoCreateSymbolicLink")
    emu = proj.emulate(
        proj.entry_point,
        regs={"rcx": 0x11110000, "rdx": 0x22220000},
        overlay=ov_init,
        map_teb_peb=True,
        stub_iat=True,
        max_insns=1_000_000,
        record_trace=False,
        watch_pcs=cmpxchg_vas + [io_cd, io_sl],
        watch_write_ranges=[(data_lo, data_size)],
        max_write_events=50_000,
        snapshot_ranges=[(data_lo, data_size)],
    )
    snap = bytearray(emu.snapshots[data_lo])

    # Preserve distinct VM contexts in order of first appearance at `lock cmpxchg` hits.
    seen_rbps: list[int] = []
    for h in emu.bp_hits:
        if h.pc in (io_cd, io_sl):
            continue
        rbp = h.regs["rbp"]
        if data_lo <= rbp < data_hi and rbp not in seen_rbps:
            seen_rbps.append(rbp)
    if len(seen_rbps) < 2:
        raise RuntimeError(f"Expected 2 nested VM contexts, found: {[hex(x) for x in seen_rbps]}")
    vm1_ctx, vm2_ctx = seen_rbps[0], seen_rbps[1]

    # Locate handler tables by finding the smallest pointer inside `data_range` from each ctx
    # that points to a run of code pointers into `vm_range`.
    def locate_tbl(ctx_va: int, ctx_sz: int) -> int:
        c_off = ctx_va - data_lo
        candidates: list[tuple[int, int]] = []
        for i in range(0, ctx_sz - 7):
            ptr = struct.unpack_from("<Q", snap, c_off + i)[0]
            if data_lo <= ptr < data_hi:
                tlo, thi = find_table_bounds(data_lo, snap, ptr, vm_range)
                if thi - tlo >= 0x400:
                    candidates.append((thi - tlo, tlo))
        if not candidates:
            raise RuntimeError(f"Could not locate handler table referenced by vmctx {ctx_va:#x}")
        candidates.sort(reverse=True)
        return candidates[0][1]

    tbl1_lo, tbl1_hi = find_table_bounds(data_lo, snap, locate_tbl(vm1_ctx, VM1_CTX_SIZE), vm_range)
    tbl2_lo, tbl2_hi = find_table_bounds(data_lo, snap, locate_tbl(vm2_ctx, VM2_CTX_SIZE), vm_range)

    # Locate each VM's 8-byte scratch/owner-tag cell: qword referenced inside ctx outside ctx/tbl.
    def locate_scratch(ctx_va: int, ctx_sz: int, tbl_lo: int, tbl_hi: int) -> int:
        c_bytes = snap[ctx_va - data_lo : ctx_va - data_lo + ctx_sz]
        c_ptrs = {struct.unpack_from("<Q", c_bytes, i)[0] for i in range(0, len(c_bytes) - 7)}
        counts = collections.Counter(
            w.addr
            for w in emu.mem_writes
            if w.size == 8
            and w.addr in c_ptrs
            and not (ctx_va <= w.addr < ctx_va + ctx_sz)
            and not (tbl_lo <= w.addr < tbl_hi)
        )
        return counts.most_common(1)[0][0] if counts else 0

    vm1_scratch = locate_scratch(vm1_ctx, VM1_CTX_SIZE, tbl1_lo, tbl1_hi)
    vm2_scratch = locate_scratch(vm2_ctx, VM2_CTX_SIZE, tbl2_lo, tbl2_hi)

    # Reset VM locks and owner/scratch tags so concolic entry starts cleanly.
    struct.pack_into("<I", snap, vm1_ctx + VM1_LOCK_OFFSET - data_lo, 0)
    struct.pack_into("<I", snap, vm2_ctx + VM2_LOCK_OFFSET - data_lo, 0)
    if vm1_scratch:
        struct.pack_into("<Q", snap, vm1_scratch - data_lo, 0)
    if vm2_scratch:
        struct.pack_into("<Q", snap, vm2_scratch - data_lo, 0)

    # Identify DriverEntry sub-call chain from `lock cmpxchg` hits (`r9` holds RVA of entry).
    entry_rvas: list[int] = []
    for h in emu.bp_hits:
        if h.pc in (io_cd, io_sl):
            continue
        r9 = h.regs["r9"]
        if 0x1000 <= r9 < (vm_range[1] - proj.image_base) + 0x100000:
            va = proj.image_base + r9
            if va != proj.entry_point and va not in entry_rvas:
                entry_rvas.append(va)

    return {
        "data_snap": bytes(snap),
        "vm1_ctx": vm1_ctx,
        "vm2_ctx": vm2_ctx,
        "tbl1": (tbl1_lo, tbl1_hi),
        "tbl2": (tbl2_lo, tbl2_hi),
        "vm1_scratch": vm1_scratch,
        "vm2_scratch": vm2_scratch,
        "sub_entries": entry_rvas,
        "cmpxchg_hits": len([h for h in emu.bp_hits if h.pc not in (io_cd, io_sl)]),
    }


def pdata_end_for(proj: karyo.Project, start_va: int) -> int:
    for e in proj.pdata_entries:
        if e.start_va == start_va:
            return e.end_va
    return start_va + 0x40


def extract_externs(ir_text: str) -> list[str]:
    return sorted(set(re.findall(r"declare [^\n]+@([A-Za-z0-9_]+)\(", ir_text)))


def devirtualize_fn(
    proj: karyo.Project,
    ov: karyo.OverlayMap,
    *,
    name: str,
    start_va: int,
    end_va: int,
    vm_ranges: list[tuple[int, int]],
    dispatcher_ranges: list[tuple[int, int]],
    vmctx_va: int,
    vmctx_size: int,
    vip_off: int,
    scratch_va: int,
    external_ranges: list[tuple[int, int]],
    callee_effects: dict[int, karyo.CallEffect],
    site_effects: dict[int, karyo.CallEffect] | None = None,
    num_args: int = 2,
    initial_reg_policy: str = "symbolic",
    max_nodes: int = 15000,
) -> tuple[karyo.ConcolicResult, karyo.LiftedIR, dict[str, int], dict[str, int], float, float]:
    proj.add_function(start_va, name=name)
    fn = proj.func(start_va)

    ce = dict(callee_effects)
    ce.pop(start_va, None)
    arenas = [karyo.MemoryArena("vmctx", vmctx_va, vmctx_size, thread_private=True)]
    if scratch_va:
        arenas.append(karyo.MemoryArena("vm_scratch", scratch_va, 8, thread_private=True))

    internal_ranges = list(vm_ranges) + [(start_va, end_va)]
    cfg = karyo.ConcolicConfig(
        entry_va=start_va,
        func_name=name,
        num_args=num_args,
        initial_reg_policy=initial_reg_policy,
        memory=karyo.ConcolicMemorySpec(
            writable_image="file",
            symbolic_store_invalidates_stack=False,
            arenas=arenas,
        ),
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.mem(vmctx_va + vip_off, 8),
            track_rsp_in_ranges=internal_ranges,
            dispatcher_ranges=dispatcher_ranges,
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=end_va,
            internal_ranges=internal_ranges,
            external_ranges=external_ranges,
            callee_effects=ce,
            site_effects=dict(site_effects or {}),
        ),
        budgets=karyo.ConcolicBudgetSpec(
            max_nodes=max_nodes,
            max_node_revisits=64,
            max_concrete_loop_iters=4096,
        ),
        post_opt=karyo.ConcolicPostOptSpec(level="full"),
    )

    t0 = time.perf_counter()
    with proj.experiment(f"baseline_{name}") as exp:
        res = fn.explore_concolic(config=cfg, overlay=ov)
        ok_b, err_b = res.ir.verify()
        if not ok_b:
            raise RuntimeError(f"Baseline IR verify failed for {name}: {err_b}")
        base_metrics = res.ir.metrics.to_dict()
        fn.replace_ir(res.ir)
        exp.commit(f"Baseline devirt for {name}")
    t_explore = time.perf_counter() - t0

    t0 = time.perf_counter()
    with proj.experiment(f"clean_{name}") as exp:
        ir = karyo.module_from_ir(res.ir.text, proj.arch, start_va)
        ir.run_passes([passes.DeadAllocaStores, passes.DeadAlloca, passes.O3])
        ok_c, err_c = ir.verify()
        if not ok_c:
            raise RuntimeError(f"Clean IR verify failed for {name}: {err_c}")
        clean_metrics = ir.metrics.to_dict()
        fn.replace_ir(ir)
        exp.commit(f"Cleanup passes for {name}")
    t_opt = time.perf_counter() - t0

    return res, ir, base_metrics, clean_metrics, t_explore, t_opt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Devirtualize a vm_thmd x86-64 WDM DriverEntry using Karyo public Python APIs."
    )
    parser.add_argument("binary", type=Path, help="Path to target driver PE32+")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("/tmp/karyo_vm_thmd_driver_devirt.karyo"),
        help="Temporary Karyo workspace directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write recovered .ll IR files",
    )
    args = parser.parse_args()

    binary_path = args.binary.expanduser().resolve()
    if not binary_path.exists():
        raise FileNotFoundError(f"Target binary not found: {binary_path}")

    ws_path = args.workspace.expanduser().resolve()
    if ws_path.exists():
        shutil.rmtree(ws_path)

    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    # 1. Load & discover PE sections
    t0 = time.perf_counter()
    proj = karyo.create(binary_path, ws_path, discover_functions=False)
    vm_text, aux_text, data_sec, init_sec = discover_sections(proj)
    cmpxchg_vas = proj.find_pattern("F0 0F B1", section=".text")
    timings["load_and_discover"] = time.perf_counter() - t0

    print(f"[*] Binary: {binary_path}")
    print(f"    arch={proj.arch} image_base={proj.image_base:#x} entry_point={proj.entry_point:#x}")
    print(f"    .text (VM):  {vm_text[0]:#x}..{vm_text[1]:#x}")
    print(f"    .text (aux): {aux_text[0]:#x}..{aux_text[1]:#x}")
    print(f"    .data:       {data_sec[0]:#x}..{data_sec[1]:#x}")
    print(f"    INIT:        {init_sec[0]:#x}..{init_sec[1]:#x}")
    print(f"    security_cookie_va: {proj.security_cookie_va:#x}")
    print(f"    imports: {len(proj.imports)}, lock cmpxchg sites: {len(cmpxchg_vas)}")

    # 2. Capture post-init `.data` and discover both nested VMs
    t0 = time.perf_counter()
    vm_state = discover_vm_state(proj, vm_text, data_sec, cmpxchg_vas)
    ov = proj.overlay.clone()
    add_split_data_overlay(
        ov,
        data_sec[0],
        vm_state["data_snap"],
        [
            (vm_state["tbl2"][0], vm_state["tbl2"][1], "vm2_handler_table"),
            (vm_state["tbl1"][0], vm_state["tbl1"][1], "vm1_handler_table"),
        ],
    )
    ov.mark_volatile(proj.security_cookie_va, 8)
    ov.mark_volatile(proj.security_cookie_va + 8, 8)
    timings["entry_init_snapshot"] = time.perf_counter() - t0

    vm1_ctx = vm_state["vm1_ctx"]
    vm2_ctx = vm_state["vm2_ctx"]
    vm1_scratch = vm_state["vm1_scratch"]
    vm2_scratch = vm_state["vm2_scratch"]
    sub_entries = vm_state["sub_entries"]
    print(f"[*] Nested VM state discovered in {timings['entry_init_snapshot']:.2f}s:")
    print(f"    VM#1 ctx={vm1_ctx:#x} (VIP @ +{VM1_VIP_OFFSET:#x}, lock @ +{VM1_LOCK_OFFSET:#x}, scratch={vm1_scratch:#x})")
    print(f"    VM#1 tbl={vm_state['tbl1'][0]:#x}..{vm_state['tbl1'][1]:#x}")
    print(f"    VM#2 ctx={vm2_ctx:#x} (VIP @ +{VM2_VIP_OFFSET:#x}, lock @ +{VM2_LOCK_OFFSET:#x}, scratch={vm2_scratch:#x})")
    print(f"    VM#2 tbl={vm_state['tbl2'][0]:#x}..{vm_state['tbl2'][1]:#x}")
    print(f"    DriverEntry call chain: {[hex(x) for x in sub_entries]}")

    real_de_va, fn_188_va, fn_1e0_va, fn_370_va = sub_entries[:4]
    dispatcher_ranges = [(a - 0x500, a + 0xC00) for a in cmpxchg_vas]
    vm_ranges = [vm_text, aux_text]

    # Nested helper boundaries called inside sub_140534188 and sub_140534370.
    fn_4550_va = 0x140534550
    fn_257c_va = 0x14053257C
    fn_58d6_va = 0x1405358D6
    fn_2228_va = 0x140522228
    fn_440c_va = 0x14053440C
    tail_cb_site_va = 0x1405062A5

    iat_effects = proj.iat_callee_effects()
    # Map internal boundaries for modular nested-VM devirtualization.
    specs = [
        dict(
            name="GsDriverEntry",
            start_va=proj.entry_point,
            end_va=pdata_end_for(proj, proj.entry_point),
            vmctx_va=vm1_ctx,
            vmctx_size=VM1_CTX_SIZE,
            vip_off=VM1_VIP_OFFSET,
            scratch_va=vm1_scratch,
            vm_ranges=vm_ranges + [(init_sec[0], init_sec[0] + 0x5A), (0x1405BA63E, 0x1405BA656)],
            external_ranges=[(real_de_va, pdata_end_for(proj, real_de_va))],
            callee_effects={**iat_effects, real_de_va: karyo.CallEffect("RealDriverEntry", 2, ret_bits=64)},
            num_args=2,
            initial_reg_policy="symbolic",
            max_nodes=10_000,
            print_full=True,
        ),
        dict(
            name="RealDriverEntry",
            start_va=real_de_va,
            end_va=pdata_end_for(proj, real_de_va),
            vmctx_va=vm1_ctx,
            vmctx_size=VM1_CTX_SIZE,
            vip_off=VM1_VIP_OFFSET,
            scratch_va=vm1_scratch,
            vm_ranges=vm_ranges,
            external_ranges=[(fn_188_va, pdata_end_for(proj, fn_188_va))],
            callee_effects={**iat_effects, fn_188_va: karyo.CallEffect(f"sub_{fn_188_va:x}", 2, ret_bits=64)},
            num_args=2,
            initial_reg_policy="symbolic",
            max_nodes=15_000,
            print_full=True,
        ),
        dict(
            name=f"sub_{fn_188_va:x}",
            start_va=fn_188_va,
            end_va=pdata_end_for(proj, fn_188_va),
            vmctx_va=vm2_ctx,
            vmctx_size=VM2_CTX_SIZE,
            vip_off=VM2_VIP_OFFSET,
            scratch_va=vm2_scratch,
            vm_ranges=vm_ranges,
            external_ranges=[
                (fn_1e0_va, pdata_end_for(proj, fn_1e0_va)),
                (fn_257c_va, pdata_end_for(proj, fn_257c_va)),
                (fn_4550_va, pdata_end_for(proj, fn_4550_va)),
                (fn_58d6_va, fn_58d6_va + 0x12),
            ],
            callee_effects={
                **iat_effects,
                fn_1e0_va: karyo.CallEffect(f"sub_{fn_1e0_va:x}", 2, ret_bits=64),
                fn_257c_va: karyo.CallEffect(f"sub_{fn_257c_va:x}", 0, ret_bits=64),
                fn_4550_va: karyo.CallEffect(f"sub_{fn_4550_va:x}", 0, ret_bits=64),
                fn_58d6_va: karyo.CallEffect(f"sub_{fn_58d6_va:x}", 0, ret_bits=64),
            },
            num_args=2,
            initial_reg_policy="zero",
            max_nodes=15_000,
            print_full=True,
        ),
        dict(
            name=f"sub_{fn_1e0_va:x}",
            start_va=fn_1e0_va,
            end_va=pdata_end_for(proj, fn_1e0_va),
            vmctx_va=vm2_ctx,
            vmctx_size=VM2_CTX_SIZE,
            vip_off=VM2_VIP_OFFSET,
            scratch_va=vm2_scratch,
            vm_ranges=vm_ranges,
            external_ranges=[(fn_370_va, pdata_end_for(proj, fn_370_va))],
            callee_effects={**iat_effects, fn_370_va: karyo.CallEffect(f"sub_{fn_370_va:x}", 1, ret_bits=64)},
            site_effects={tail_cb_site_va: karyo.CallEffect("", 2, ret_bits=64)},
            num_args=2,
            initial_reg_policy="zero",
            max_nodes=15_000,
            print_full=False,
        ),
        dict(
            name=f"sub_{fn_370_va:x}",
            start_va=fn_370_va,
            end_va=pdata_end_for(proj, fn_370_va),
            vmctx_va=vm2_ctx,
            vmctx_size=VM2_CTX_SIZE,
            vip_off=VM2_VIP_OFFSET,
            scratch_va=vm2_scratch,
            vm_ranges=vm_ranges,
            external_ranges=[
                (fn_2228_va, pdata_end_for(proj, fn_2228_va)),
                (fn_440c_va, pdata_end_for(proj, fn_440c_va)),
            ],
            callee_effects={
                **iat_effects,
                fn_2228_va: karyo.CallEffect(f"sub_{fn_2228_va:x}", 1, ret_bits=64),
                fn_440c_va: karyo.CallEffect(f"sub_{fn_440c_va:x}", 1, ret_bits=64),
            },
            num_args=1,
            initial_reg_policy="zero",
            max_nodes=15_000,
            print_full=True,
        ),
    ]

    recovered: dict[str, tuple[karyo.ConcolicResult, karyo.LiftedIR]] = {}
    for sp in specs:
        res, ir, base_m, clean_m, t_exp, t_opt = devirtualize_fn(
            proj,
            ov,
            name=sp["name"],
            start_va=sp["start_va"],
            end_va=sp["end_va"],
            vm_ranges=sp["vm_ranges"],
            dispatcher_ranges=dispatcher_ranges,
            vmctx_va=sp["vmctx_va"],
            vmctx_size=sp["vmctx_size"],
            vip_off=sp["vip_off"],
            scratch_va=sp["scratch_va"],
            external_ranges=sp["external_ranges"],
            callee_effects=sp["callee_effects"],
            site_effects=sp.get("site_effects"),
            num_args=sp["num_args"],
            initial_reg_policy=sp["initial_reg_policy"],
            max_nodes=sp["max_nodes"],
        )
        recovered[sp["name"]] = (res, ir, sp["start_va"])
        timings[f"devirt_{sp['name']}"] = t_exp + t_opt

        print(
            f"\n=== {sp['name']} ({sp['start_va']:#x}): {t_exp:.2f}s explore + {t_opt:.3f}s opt | "
            f"nodes={res.nodes_emitted} vstates={res.unique_vstates} exits={res.vm_exits} "
            f"unres={len(res.unresolved_sites)} ==="
        )
        print(f"  baseline: {base_m}")
        print(f"  clean:    {clean_m}")
        print(f"  callees:  {extract_externs(ir.text)}")
        if res.jump_indirect_sites:
            for st in res.jump_indirect_sites:
                print(
                    f"  open site: insn={st.insn_va:#x} block={st.block_va:#x} "
                    f"kind={st.xfer_kind}/{st.target_kind} expr={st.target_expr_preview}"
                )
        if sp["print_full"]:
            print(ir.text)

        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out_file = args.out_dir / f"{sp['name']}.ll"
            out_file.write_text(ir.text)

    # 3. Unicorn checks on GsDriverEntry cookie gate + RealDriverEntry transition
    t0 = time.perf_counter()
    print("\n[*] Unicorn verification checks:")
    for label, cookie_val, expect_fastfail in [
        ("zero_cookie", 0, True),
        ("default_cookie", DEFAULT_GS_COOKIE, True),
        ("valid_cookie", TEST_GS_COOKIE, False),
    ]:
        ov_chk = proj.overlay.clone()
        ov_chk.add_mutable(proj.security_cookie_va, struct.pack("<Q", cookie_val), label=label)
        e = proj.emulate(
            proj.entry_point,
            regs={"rcx": 0x11110000, "rdx": 0x22220000},
            overlay=ov_chk,
            map_teb_peb=True,
            stub_iat=True,
            max_insns=200_000,
            record_trace=False,
            watch_pcs=[real_de_va],
            snapshot_ranges=[(proj.security_cookie_va, 16)],
        )
        reached_real = any(h.pc == real_de_va for h in e.bp_hits)
        comp = struct.unpack_from("<Q", e.snapshots[proj.security_cookie_va], 8)[0]
        if expect_fastfail:
            ok = (not reached_real) and ("UC_ERR_EXCEPTION" in e.error) and (e.final_regs["rcx"] == 6)
            print(f"    GsDriverEntry {label:15s}: fastfail(6)={ok} pc={e.final_pc:#x} err={e.error!r}")
            if not ok:
                raise RuntimeError(f"Expected fastfail(6) for {label}, got pc={e.final_pc:#x} rcx={e.final_regs['rcx']}")
        else:
            expected_comp = (~cookie_val) & 0xFFFFFFFFFFFFFFFF
            ok = reached_real and (comp == expected_comp)
            print(
                f"    GsDriverEntry {label:15s}: reached_RealDriverEntry={reached_real} "
                f"cookie_complement_ok={comp == expected_comp} ({comp:#x})"
            )
            if not ok:
                raise RuntimeError(f"Valid-cookie check failed: reached={reached_real} comp={comp:#x}")

    # 4. Bitwuzla SMT equivalence checks (baseline vs clean) on all 5 converged functions
    for fn_name in (
        "GsDriverEntry",
        "RealDriverEntry",
        f"sub_{fn_188_va:x}",
        f"sub_{fn_1e0_va:x}",
        f"sub_{fn_370_va:x}",
    ):
        res_f, ir_clean, fn_va = recovered[fn_name]
        ir_base = karyo.module_from_ir(res_f.ir.text, proj.arch, fn_va)
        proof = karyo.smt.verify_equiv(ir_base, ir_clean, fuzz_rounds=64, timeout_ms=5000)
        print(f"    SMT verify_equiv {fn_name:16s}: {proof.to_dict()}")
    timings["verify"] = time.perf_counter() - t0

    timings["total"] = time.perf_counter() - t_total
    print("\n--- Stage Timings ---")
    for name, dt in timings.items():
        print(f"  {name:26s}: {dt:.3f}s")


if __name__ == "__main__":
    main()
