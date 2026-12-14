#!/usr/bin/env python3
"""Complete, clean, CLI-driven end-to-end full-binary devirtualizer for AuraStealer (x64-vm).

Built using ONLY Karyo's Python API (import karyo).
"""
from __future__ import annotations

import argparse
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


def align(v: int, a: int = 0x1000) -> int:
    return (v + a - 1) & ~(a - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end full-binary devirtualizer for AuraStealer (x64-vm)")
    parser.add_argument("--binary", required=True, type=Path, help="Path to input PE binary (e.g. sample/357)")
    parser.add_argument("--out", type=Path, help="Path to output patched PE binary")
    parser.add_argument("--workspace", type=Path, help="Path to Karyo workspace directory")
    parser.add_argument("--dump-ir", type=Path, help="Directory to write LLVM IR .ll files for devirtualized functions")
    parser.add_argument("--verify-djb2", type=lambda x: int(x, 0), help="VA of djb2 function to verify via emulation (e.g. 0x140937baa)")
    args = parser.parse_args()

    binary_path = args.binary.resolve()
    if not binary_path.exists():
        print(f"Error: binary {binary_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    ws_path = args.workspace.resolve() if args.workspace else binary_path.with_suffix(".karyo")
    if ws_path.exists():
        shutil.rmtree(ws_path)

    print(f"[*] Initializing Karyo workspace for {binary_path.name} at {ws_path}...")
    t_start = time.perf_counter()
    proj = karyo.create(binary_path, ws_path)
    ib = proj.image_base
    sections = {s["name"]: s for s in proj.sections}
    text_sec = sections[".text"]
    data_sec = sections[".data"]

    # 1. Discover PE layout, .pdata protected functions & wildcards
    # AuraStealer redirects EXCEPTION_TABLE to a packer-generated table covering the prepended
    # VM region, while the `.pdata` section retains the original native RUNTIME_FUNCTION table.
    pdata_sec = sections.get(".pdata")
    native_pdata_starts: set[int] = set()
    if pdata_sec is not None:
        raw_pdata = proj.overlay.read(pdata_sec["va"], pdata_sec["virtual_size"]) or b""
        for off in range(0, len(raw_pdata) - 11, 12):
            beg_rva, end_rva, _ = struct.unpack_from("<III", raw_pdata, off)
            if beg_rva and end_rva > beg_rva:
                native_pdata_starts.add(ib + beg_rva)
    pdatas = [p for p in proj.pdata_entries if not native_pdata_starts or p.start_va in native_pdata_starts]
    vm_lo = text_sec["va"]
    vm_hi = min(p.start_va for p in pdatas) & ~0xFFF
    text_end = text_sec["va"] + align(max(text_sec["virtual_size"], text_sec["raw_size"]))
    data_va = data_sec["va"]
    data_sz = data_sec["virtual_size"]

    vm_protected_pdatas: list[karyo.PDataEntry] = []
    for p in pdatas:
        if p.start_va < vm_hi or p.end_va <= p.start_va:
            continue
        # Long prologues must be walked to the end, not just 24 instructions.
        for ins in proj.disasm(p.start_va, max_insns=256):
            if ins["va"] >= p.end_va:
                break
            if ins["mnemonic"] == "jmp" and ins["direct_target"] is not None:
                if vm_lo <= ins["direct_target"] < vm_hi:
                    vm_protected_pdatas.append(p)
                    break

    cmpxchg_hits = proj.find_pattern("F0 0F B1", va_range=(vm_lo, vm_hi))
    chkstk_hits = proj.find_pattern("48 83 EC 10 4C 89 14 24 4C 89 5C 24 08 4D 33 DB", va_range=(vm_hi, text_end))
    memset_hits = proj.find_pattern("48 8B C1 4C 8B C9 4C 8D 15 ?? ?? ?? ?? 0F B6 D2", va_range=(vm_hi, text_end))
    memcpy_hits = proj.find_pattern("48 8B C1 4C 8D 15 ?? ?? ?? ?? 49 83 F8 0F", va_range=(vm_hi, text_end))

    if not cmpxchg_hits:
        print("Error: No lock cmpxchg dispatchers found!", file=sys.stderr)
        sys.exit(1)

    cmpxchg_op0 = proj.disasm(cmpxchg_hits[0], max_insns=1)[0]["operands"][0]
    print(
        f"[1] PE & .pdata + Wildcard Scan in {(time.perf_counter() - t_start)*1000:.1f}ms:\n"
        f"    pdata_entries={len(pdatas)}  vm_protected_funcs={len(vm_protected_pdatas)}  dispatchers={len(cmpxchg_hits)}\n"
        f"    __chkstk={chkstk_hits[0]:#x}  memset={memset_hits[0]:#x}  memcpy={memcpy_hits[0]:#x}"
    )

    # 2. Fast-Path Watchpoint Auto-Discovery (<20ms)
    djb2_va = args.verify_djb2 if args.verify_djb2 is not None else 0x140937BAA
    t_emu0 = time.perf_counter()
    emu1 = proj.emulate(
        djb2_va,
        regs={"rcx": ib},
        record_trace=False,
        map_teb_peb=True,
        stub_iat=True,
        max_insns=50000,
        watch_pcs=cmpxchg_hits,
        max_bp_hits=16,
        watch_write_ranges=[(data_va, data_sz)],
        max_write_events=30000,
        snapshot_ranges=[(data_va, data_sz)],
    )
    assert emu1.bp_hits, "Expected watch_pcs hit on lock cmpxchg!"

    base_r = cmpxchg_op0["base_reg"]
    idx_r = cmpxchg_op0["index_reg"]
    r_a = emu1.bp_hits[0].regs[base_r]
    r_b = emu1.bp_hits[0].regs[idx_r]
    ctx0, lock_off = (r_a, r_b) if r_a > r_b else (r_b, r_a)

    ctx_writes: dict[int, list[tuple[int, int, int]]] = {}
    tbl_addrs: set[int] = set()
    for w in emu1.mem_writes:
        if ctx0 <= w.addr < ctx0 + 0x300:
            ctx_writes.setdefault(w.addr - ctx0, []).append((w.step, w.size, w.value))
        elif w.size == 8 and vm_lo <= w.value < vm_hi:
            tbl_addrs.add(w.addr)

    tbl_min = min(tbl_addrs)
    tbl_max = max(tbl_addrs) + 8
    tbl_cnt = len(tbl_addrs)
    vip_off = next(off for off, ws in ctx_writes.items() if sum(1 for _, sz, v in ws if sz == 8 and vm_lo <= v < vm_hi) >= 3)
    tbl_off = next(off for off, ws in ctx_writes.items() if any(sz == 8 and v == tbl_min for _, sz, v in ws))
    rkey_off = max((sum(1 for _, sz, _ in ws if sz == 4), off) for off, ws in ctx_writes.items() if sum(1 for _, sz, _ in ws if sz == 4) >= 6)[1]

    post_data = bytearray(emu1.snapshots[data_va])
    struct.pack_into("<I", post_data, (ctx0 + lock_off) - data_va, 1)
    ov_boot = proj.overlay
    ov_boot.add_mutable(data_va, bytes(post_data), label="post_boot_data")
    emu2 = proj.emulate(
        djb2_va,
        regs={"rcx": ib},
        overlay=ov_boot,
        record_trace=False,
        map_teb_peb=True,
        max_insns=5000,
        watch_pcs=cmpxchg_hits,
        max_bp_hits=8,
    )
    ctx1 = next(
        max(bh.regs[base_r], bh.regs[idx_r])
        for bh in emu2.bp_hits
        if max(bh.regs[base_r], bh.regs[idx_r]) != ctx0
    )
    print(
        f"[2] Fast-Path Watchpoint Auto-Discovery completed in {(time.perf_counter() - t_emu0)*1000:.1f}ms:\n"
        f"    ctx_slot0={ctx0:#x}  ctx_slot1={ctx1:#x}  lock={lock_off:#x} vip={vip_off:#x} tbl={tbl_off:#x} rkey={rkey_off:#x}\n"
        f"    handler_table={tbl_min:#x} ({tbl_cnt} entries)"
    )

    # 3. Setup overlay and batch config for ALL VM-protected functions
    struct.pack_into("<I", post_data, (ctx1 + lock_off) - data_va, 0)
    devirt_ov = proj.overlay
    devirt_ov.add_mutable(data_va, bytes(post_data), label="vm_boot_data")
    devirt_ov.add_const(tbl_min, bytes(post_data[tbl_min - data_va : tbl_max - data_va]), label="vm_handler_table")

    dispatcher_ranges = [(a - 0x500, a + 0xC00) for a in cmpxchg_hits]
    custom_syms: dict[int, karyo.CallEffect | tuple[str, int] | tuple[str, int, int]] = {
        memset_hits[0]: ("memset", 3),
        memcpy_hits[0]: ("memcpy", 3),
    }

    batch_cfgs = [
        karyo.ConcolicConfig(
            entry_va=p.start_va,
            func_name=f"sub_{p.start_va:x}",
            initial_regs={"RBP": ctx1},
            initial_reg_policy="zero",
            # The VM context pool has two slots, 0x1A0 apart. The dispatcher's rbp selects the
            # live slot, so promote both and key VIP/rolling-key loads off rbp.
            memory=karyo.ConcolicMemorySpec(
                arenas=[karyo.MemoryArena("vmctx", ctx0 - 0x100, (ctx1 - ctx0) + 0x700, thread_private=True)],
            ),
            node_key=karyo.NodeKeySpec(
                vpc_expr=karyo.StateExpr.mem(karyo.StateExpr.reg("RBP") + vip_off, 8),
                track_rsp_in_ranges=[(vm_lo, vm_hi)],
                hash_call_stack=True,
                key_exprs=[
                    karyo.StateExpr.reg("RBP"),
                    karyo.StateExpr.mem(karyo.StateExpr.reg("RBP") + rkey_off, 4),
                ],
                dispatcher_ranges=dispatcher_ranges,
                dispatcher_stack_window=0xD0,
                dispatcher_stack_value_ranges=[(vm_lo, text_end), (0x80000, text_end - ib)],
            ),
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=p.end_va,
                internal_ranges=[(vm_lo, vm_hi)],
                external_ranges=[(vm_hi, text_end)],
                noop_vas=[chkstk_hits[0]],
                callee_effects=custom_syms,
                speculative_indirect_tail_calls=True,
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=200000, max_node_revisits=16),
        )
        for p in vm_protected_pdatas
    ]

    print(f"[3] Starting batch concolic exploration across ALL {len(batch_cfgs)} VM functions...")
    t_batch0 = time.perf_counter()
    with proj.experiment("devirt_all_aurastealer") as exp:
        batch_res = proj.explore_concolic_batch(batch_cfgs, overlay=devirt_ov)
        for p, r in zip(vm_protected_pdatas, batch_res):
            ok, err = r.ir.verify()
            if not ok:
                print(f"Error: IR verification failed on {p.start_va:#x}: {err}", file=sys.stderr)
                sys.exit(1)
        exp.commit("Devirtualized all AuraStealer VM functions")
    t_batch = time.perf_counter() - t_batch0
    print(f"[3] Devirtualized and verified {len(batch_res)} functions in {t_batch:.2f}s ({(t_batch/len(batch_res))*1000:.1f}ms/fn avg).")

    # Discover any non-.pdata VM-protected helpers called by the devirtualized functions
    known_vas = {p.start_va for p in vm_protected_pdatas}
    extra_helper_vas: list[int] = []
    for r in batch_res:
        for tgt_va in r.ir.external_call_targets:
            if tgt_va in known_vas or tgt_va < vm_hi or tgt_va >= text_end:
                continue
            known_vas.add(tgt_va)
            for ins in proj.disasm(tgt_va, max_insns=16):
                if ins["mnemonic"] == "jmp" and ins["direct_target"] is not None:
                    if vm_lo <= ins["direct_target"] < vm_hi:
                        extra_helper_vas.append(tgt_va)
                        break
    if extra_helper_vas:
        print(f"[3b] Found {len(extra_helper_vas)} non-.pdata VM-protected helpers; devirtualizing...")
        extra_cfgs = [
            karyo.ConcolicConfig(
                entry_va=va,
                func_name=f"sub_{va:x}",
                initial_regs={"RBP": ctx1},
                initial_reg_policy="zero",
                memory=karyo.ConcolicMemorySpec(
                    arenas=[karyo.MemoryArena("vmctx", ctx0 - 0x100, (ctx1 - ctx0) + 0x700, thread_private=True)],
                ),
                node_key=karyo.NodeKeySpec(
                    vpc_expr=karyo.StateExpr.mem(karyo.StateExpr.reg("RBP") + vip_off, 8),
                    track_rsp_in_ranges=[(vm_lo, vm_hi)],
                    hash_call_stack=True,
                    key_exprs=[
                        karyo.StateExpr.reg("RBP"),
                        karyo.StateExpr.mem(karyo.StateExpr.reg("RBP") + rkey_off, 4),
                    ],
                    dispatcher_ranges=dispatcher_ranges,
                    dispatcher_stack_window=0xD0,
                    dispatcher_stack_value_ranges=[(vm_lo, text_end), (0x80000, text_end - ib)],
                ),
                call_boundary=karyo.CallBoundarySpec(
                    entry_end_va=va + 0x40,
                    internal_ranges=[(vm_lo, vm_hi)],
                    external_ranges=[(vm_hi, text_end)],
                    noop_vas=[chkstk_hits[0]],
                    callee_effects=custom_syms,
                    speculative_indirect_tail_calls=True,
                ),
                budgets=karyo.ConcolicBudgetSpec(max_nodes=200000, max_node_revisits=16),
            )
            for va in extra_helper_vas
        ]
        with proj.experiment("devirt_extra_helpers") as exp2:
            extra_res = proj.explore_concolic_batch(extra_cfgs, overlay=devirt_ov)
            for va, er in zip(extra_helper_vas, extra_res):
                ok, err = er.ir.verify()
                if not ok:
                    print(f"Error: IR verification failed on helper {va:#x}: {err}", file=sys.stderr)
                    sys.exit(1)
            exp2.commit("Devirtualized non-.pdata VM helpers")
        batch_res.extend(extra_res)

    # 4. Optional IR dumping
    if args.dump_ir:
        args.dump_ir.mkdir(parents=True, exist_ok=True)
        for p, r in zip(vm_protected_pdatas, batch_res):
            ir_path = args.dump_ir / f"sub_{p.start_va:x}.ll"
            ir_path.write_text(r.ir.text)
        print(f"[*] Dumped LLVM IR for {len(batch_res)} functions to {args.dump_ir}")

    # 5. Optional binary patching (only patch functions free of live COFF-forbidden markers;
    #    wipe the dead VM handler region only when every protected function compiled cleanly).
    patched_pe_candidate = None
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)

        def is_coff_ready(r: karyo.ConcolicResult) -> bool:
            for ins in r.ir.graph().instructions():
                callee = ins.callee or ""
                if callee == "karyo.jump_indirect":
                    return False
                if callee.startswith("karyo.intrinsic.") and callee != "karyo.intrinsic.fastfail":
                    return False
                if callee.startswith("karyo.x86."):
                    return False
            return True

        patchable = [r for r in batch_res if is_coff_ready(r)]
        wipe_ranges = [(vm_lo, vm_hi - vm_lo)] if len(patchable) == len(batch_res) else []
        print(f"[*] Emitting patched PE binary ({len(patchable)}/{len(batch_res)} complete functions) to {args.out}...")
        rep = proj.patch_binary(
            args.out,
            functions=patchable,
            wipe_ranges=wipe_ranges,
            extra_symbols={"memcpy": memcpy_hits[0], "memmove": memcpy_hits[0], "memset": memset_hits[0]},
        )
        print(f"[*] Successfully wrote patched binary to {args.out}: {rep.to_dict()['karyo_section_size']} bytes placed at {rep.karyo_section_va:#x}")
        patched_pe_candidate = args.out

    # 6. Optional djb2 emulation equivalence check (against emitted patched PE on disk when --out is given!)
    if args.verify_djb2 is not None:
        eq = proj.func(args.verify_djb2).verify_by_emulation(
            candidate=patched_pe_candidate,
            inputs=[
                karyo.InputCase(args=[b"hello\x00"]),
                karyo.InputCase(args=[b"NtAllocateVirtualMemory\x00"]),
                karyo.InputCase(args=[b"\x00"]),
            ],
            max_insns=250000,
        )
        print(f"[*] verify_by_emulation({args.verify_djb2:#x}): {eq.to_dict()}")
        if not eq.passed:
            sys.exit(2)

    print("[*] All operations completed successfully!")


if __name__ == "__main__":
    main()
