#!/usr/bin/env python3
"""Devirtualizer for vm_thmd (x86-64 PE32+) using ONLY Karyo public Python APIs.

Pipeline:
  1. Opens the PE32+ binary in a temporary Karyo workspace (`discover_functions=False`),
     locates the non-`.text` executable VM section containing the PE entry point, and
     finds `.text` `.pdata` functions that jump directly into the VM section.
  2. Runs a single Unicorn micro-emulation from `proj.entry_point` (`map_teb_peb=True`,
     `stub_iat=True`) to capture the initialized VM runtime section (relocated handler
     tables and context structs) and auto-discover `vmctx` (`rbp` at `lock cmpxchg`
     VM-lock sites) and the VM's 8-byte scratch cell outside `vmctx`.
  3. Runs VPC-sensitive concolic exploration (`explore_concolic`, `post_opt="full"`)
     keyed on `[vmctx + 0x154]` with `vmctx` and `vm_scratch` promoted as thread-private
     memory arenas, followed by `DeadAllocaStores`, `DeadAlloca`, and `O3`.
  4. Verifies structural LLVM IR validity (`ir.verify()`), Unicorn relocated-PE
     differential equivalence (`fn.verify_by_emulation`) across diverse `b` edge cases
     (plus trap checks for `b == 0` and `a != expected`), and reports Bitwuzla SMT
     equivalence status (`karyo.smt.verify_equiv`).
"""
from __future__ import annotations

import argparse
import collections
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "build" / "python", REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import karyo
from karyo import passes

# VM context offset holding the 64-bit virtual instruction pointer (VIP).
VM_VIP_OFFSET = 0x154
# Span covering the primary VM context structure rooted at `rbp`.
VM_CTX_SIZE = 0x240


def align_up(value: int, alignment: int = 0x1000) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def discover_sections(
    proj: karyo.Project,
) -> tuple[tuple[int, int, str], tuple[int, int, str]]:
    """Locate `.text` and the executable VM section containing `proj.entry_point`."""
    text_sec: tuple[int, int, str] | None = None
    vm_sec: tuple[int, int, str] | None = None
    ep = proj.entry_point

    for sec in proj.sections:
        if "x" not in sec.get("perm", ""):
            continue
        lo = sec["va"]
        hi = lo + max(sec["virtual_size"], sec["raw_size"])
        name = sec["name"]
        if name.lower() == ".text":
            text_sec = (lo, hi, name)
        elif lo <= ep < hi:
            vm_sec = (lo, hi, name)

    if text_sec is None or vm_sec is None:
        raise RuntimeError(
            f"Could not locate .text ({text_sec}) or VM section containing EP {ep:#x} ({vm_sec})"
        )
    return text_sec, vm_sec


def find_virtualized_functions(
    proj: karyo.Project,
    text_range: tuple[int, int],
    vm_range: tuple[int, int],
) -> list[tuple[int, int, int]]:
    """Find `.text` `.pdata` functions that branch directly into `vm_range`.

    Returns a list of `(start_va, end_va, jmp_target_va)`.
    """
    text_lo, text_hi = text_range
    vm_lo, vm_hi = vm_range
    targets: list[tuple[int, int, int]] = []

    for entry in proj.pdata_entries:
        if not (text_lo <= entry.start_va < text_hi):
            continue
        for ins in proj.disasm(entry.start_va, max_insns=64):
            if ins["va"] >= entry.end_va:
                break
            tgt = ins["direct_target"]
            if tgt is not None and vm_lo <= tgt < vm_hi:
                targets.append((entry.start_va, entry.end_va, tgt))
                break

    if not targets:
        raise RuntimeError("No .text .pdata functions jump into the VM section.")
    return targets


def capture_vm_init_state(
    proj: karyo.Project,
    vm_range: tuple[int, int],
    vm_sec_name: str,
) -> tuple[bytes, list[int], int, int]:
    """Emulate PE entry point to snapshot post-init VM section and locate VM arenas.

    Returns `(vm_snapshot, cmpxchg_vas, vmctx_va, vm_scratch_va)`.
    """
    vm_lo, vm_hi = vm_range
    vm_size = vm_hi - vm_lo
    cmpxchg_vas = proj.find_pattern("F0 0F B1", section=vm_sec_name)
    if not cmpxchg_vas:
        raise RuntimeError(f"No `lock cmpxchg` VM-lock sites found in section {vm_sec_name}")

    emu = proj.emulate(
        proj.entry_point,
        map_teb_peb=True,
        stub_iat=True,
        max_insns=2_000_000,
        record_trace=False,
        watch_pcs=cmpxchg_vas,
        watch_write_ranges=[(vm_lo, vm_size)],
        max_write_events=50_000,
        snapshot_ranges=[(vm_lo, vm_size)],
    )
    snap = emu.snapshots.get(vm_lo)
    if snap is None:
        raise RuntimeError(f"Failed to snapshot VM section {vm_lo:#x}..{vm_hi:#x}: {emu.error}")

    # Primary VM context is the most frequent `rbp` seen at `lock cmpxchg` sites
    # (or, if none fired, fallback to the densest write cluster base).
    rbp_counts = collections.Counter(h.regs["rbp"] for h in emu.bp_hits if vm_lo <= h.regs["rbp"] < vm_hi)
    if rbp_counts:
        vmctx_va = rbp_counts.most_common(1)[0][0]
    else:
        raise RuntimeError("Entry-point emulation did not hit any VM `lock cmpxchg` sites.")

    # The VM maintains a single 8-byte global scratch slot outside `vmctx` whose
    # pointer is stored directly inside `vmctx` and written heavily during entry/exit.
    import struct

    ctx_off = vmctx_va - vm_lo
    ctx_bytes = snap[ctx_off : ctx_off + VM_CTX_SIZE]
    ctx_ptrs = {
        struct.unpack_from("<Q", ctx_bytes, i)[0]
        for i in range(0, len(ctx_bytes) - 7)
    }
    non_ctx_qwords = collections.Counter(
        w.addr
        for w in emu.mem_writes
        if w.size == 8
        and w.addr in ctx_ptrs
        and not (vmctx_va <= w.addr < vmctx_va + VM_CTX_SIZE)
    )
    if not non_ctx_qwords:
        raise RuntimeError("Could not identify VM scratch qword address referenced by vmctx.")
    vm_scratch_va = non_ctx_qwords.most_common(1)[0][0]

    return snap, cmpxchg_vas, vmctx_va, vm_scratch_va


def extract_gate_constant(ir: karyo.LiftedIR) -> int | None:
    """Read the 32-bit `icmp eq` gate constant on `rcx` from the recovered IR, if present."""
    g = ir.graph()
    entry = g.block("entry")
    if entry is None:
        return None
    for ins in entry.insts:
        if ins.opcode == "icmp" and ins.predicate == "eq":
            for op in ins.operands:
                if op.const_int is not None and op.const_int > 0xFFFF:
                    return op.const_int
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Devirtualize a vm_thmd x86-64 PE32+ binary using Karyo public Python APIs."
    )
    parser.add_argument(
        "binary",
        type=Path,
        help="Path to target PE32+ binary",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("/tmp/karyo_vm_thmd_devirt.karyo"),
        help="Path to temporary Karyo workspace directory",
    )
    parser.add_argument(
        "--out-ir",
        type=Path,
        default=None,
        help="Optional path to write the final recovered LLVM IR (.ll)",
    )
    parser.add_argument(
        "--initial-reg-policy",
        choices=("symbolic", "zero"),
        default="symbolic",
        help="Initial policy for non-argument GPRs (default: symbolic)",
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

    # 1. Create workspace & discover layout
    t0 = time.perf_counter()
    proj = karyo.create(binary_path, ws_path, discover_functions=False)
    (text_lo, text_hi, text_name), (vm_lo, vm_hi, vm_name) = discover_sections(proj)
    vm_targets = find_virtualized_functions(proj, (text_lo, text_hi), (vm_lo, vm_hi))
    timings["load_and_discover"] = time.perf_counter() - t0

    print(f"[*] Binary: {binary_path}")
    print(f"    arch={proj.arch} image_base={proj.image_base:#x} entry_point={proj.entry_point:#x}")
    print(f"    {text_name}: {text_lo:#x}..{text_hi:#x}")
    print(f"    {vm_name}: {vm_lo:#x}..{vm_hi:#x}")
    print(
        "    virtualized functions: "
        + ", ".join(f"{s:#x}..{e:#x} (jmp {t:#x})" for s, e, t in vm_targets)
    )

    # 2. Capture post-init VM state from PE entry point
    t0 = time.perf_counter()
    vm_snap, cmpxchg_vas, vmctx_va, vm_scratch_va = capture_vm_init_state(
        proj, (vm_lo, vm_hi), vm_name
    )
    ov = proj.overlay.clone()
    ov.add_mutable(vm_lo, vm_snap, label=f"{vm_name}_post_init")
    timings["entry_init_snapshot"] = time.perf_counter() - t0

    print(f"[*] VM init snapshot captured in {timings['entry_init_snapshot']:.2f}s:")
    print(f"    lock cmpxchg sites: {len(cmpxchg_vas)}")
    print(f"    vmctx arena:        {vmctx_va:#x} ({VM_CTX_SIZE:#x} bytes, VIP @ +{VM_VIP_OFFSET:#x})")
    print(f"    vm_scratch arena:   {vm_scratch_va:#x} (8 bytes)")

    dispatcher_ranges = [(a - 0x500, a + 0xC00) for a in cmpxchg_vas]

    for fn_start, fn_end, _vm_entry in vm_targets:
        fn_name = f"sub_{fn_start:x}"
        proj.add_function(fn_start, name=fn_name)
        fn = proj.func(fn_start)

        external_ranges: list[tuple[int, int]] = []
        if text_lo < fn_start:
            external_ranges.append((text_lo, fn_start))
        if fn_end < text_hi:
            external_ranges.append((fn_end, text_hi))

        cfg = karyo.ConcolicConfig(
            entry_va=fn_start,
            func_name=fn_name,
            num_args=2,
            initial_reg_policy=args.initial_reg_policy,
            memory=karyo.ConcolicMemorySpec(
                arenas=[
                    karyo.MemoryArena("vmctx", vmctx_va, VM_CTX_SIZE, thread_private=True),
                    karyo.MemoryArena("vm_scratch", vm_scratch_va, 8, thread_private=True),
                ],
            ),
            node_key=karyo.NodeKeySpec(
                vpc_expr=karyo.StateExpr.mem(vmctx_va + VM_VIP_OFFSET, 8),
                track_rsp_in_ranges=[(vm_lo, vm_hi)],
                dispatcher_ranges=dispatcher_ranges,
            ),
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=fn_end,
                internal_ranges=[(vm_lo, vm_hi), (fn_start, fn_end)],
                external_ranges=external_ranges,
            ),
            budgets=karyo.ConcolicBudgetSpec(
                max_nodes=5000,
                max_node_revisits=16,
                max_concrete_loop_iters=2048,
            ),
            post_opt=karyo.ConcolicPostOptSpec(level="full"),
        )

        # 3. Concolic exploration + baseline commit
        t0 = time.perf_counter()
        with proj.experiment(f"baseline_{fn_name}") as exp:
            res = fn.explore_concolic(config=cfg, overlay=ov)
            ok_base, err_base = res.ir.verify()
            if not ok_base:
                raise RuntimeError(f"Baseline IR verify failed for {fn_name}: {err_base}")
            base_metrics = res.ir.metrics.to_dict()
            base_ir_text = res.ir.text
            fn.replace_ir(res.ir)
            exp.commit(f"Baseline concolic devirt for {fn_name}")
        timings[f"concolic_{fn_name}"] = time.perf_counter() - t0

        print(
            f"\n[+] Concolic exploration for {fn_name} in {timings[f'concolic_{fn_name}']:.2f}s: "
            f"nodes={res.nodes_emitted} vstates={res.unique_vstates} "
            f"vm_exits={res.vm_exits} unresolved={len(res.unresolved_sites)}"
        )
        print(f"    baseline IR metrics: {base_metrics}")

        # 4. Final cleanup pass pipeline: eliminate dead arena/frame stores + scalar O3
        t0 = time.perf_counter()
        with proj.experiment(f"clean_{fn_name}") as exp:
            ir = karyo.module_from_ir(base_ir_text, proj.arch, fn_start)
            ir.run_passes([passes.DeadAllocaStores, passes.DeadAlloca, passes.O3])
            ok_clean, err_clean = ir.verify()
            if not ok_clean:
                raise RuntimeError(f"Clean IR verify failed for {fn_name}: {err_clean}")
            clean_metrics = ir.metrics.to_dict()
            fn.replace_ir(ir)
            exp.commit(f"DeadAllocaStores + DeadAlloca + O3 for {fn_name}")
        timings[f"optimize_{fn_name}"] = time.perf_counter() - t0

        print(f"[+] Optimized IR in {timings[f'optimize_{fn_name}']:.2f}s: {clean_metrics}")
        print("\n--- Final LLVM IR ---")
        print(ir.text)

        if args.out_ir is not None:
            args.out_ir.parent.mkdir(parents=True, exist_ok=True)
            args.out_ir.write_text(ir.text)
            print(f"[+] Wrote final LLVM IR to {args.out_ir}")

        # 5. Unicorn differential equivalence check (relocated PE)
        t0 = time.perf_counter()
        gate_a = extract_gate_constant(ir)
        if gate_a is None:
            raise RuntimeError("Could not extract entry gate constant from recovered IR.")

        b_values = [
            1,
            2,
            3,
            4,
            7,
            13,
            16,
            100,
            1024,
            0x7FFFFFFF,
            0xFFFFFFFF,  # -1
            0xFFFFFFFD,  # -3
            0x80000000,  # INT32_MIN
        ]
        cases = [karyo.InputCase(args=[gate_a, b]) for b in b_values]
        emu_eq = fn.verify_by_emulation(inputs=cases, overlay=ov, max_insns=500_000)

        # Confirm trapping paths on original binary: b == 0 and a != gate_a
        trap_cases = [
            (gate_a, 0, "div_by_zero"),
            (0, 3, "a_zero"),
            (7, 3, "default_main_args"),
            (gate_a - 1, 3, "gate_minus_1"),
            (gate_a + 1, 3, "gate_plus_1"),
            (0x80000000, 3, "a_int_min"),
            (0xFFFFFFFF, 3, "a_neg1"),
        ]
        trap_results: list[tuple[str, int, int, bool, str]] = []
        for a, b, label in trap_cases:
            e = proj.emulate(
                fn_start,
                regs={"rcx": a, "rdx": b},
                overlay=ov,
                map_teb_peb=True,
                stub_iat=True,
                max_insns=500_000,
                record_trace=False,
            )
            trap_results.append((label, a, b, e.halted_cleanly, e.error))
        timings[f"verify_emu_{fn_name}"] = time.perf_counter() - t0

        print(f"[*] Unicorn verify_by_emulation (a={gate_a:#x}, {len(cases)} non-zero b cases):")
        print(f"    {emu_eq.to_dict()}")
        if not emu_eq.passed:
            raise RuntimeError(f"Unicorn differential verification failed: {emu_eq.to_dict()}")

        print("[*] Original binary trapping-path checks (expected halt=False / UC_ERR_EXCEPTION):")
        for label, a, b, halted, err in trap_results:
            print(f"    {label:18s} ({a:#10x}, {b:2d}): halted={halted} err={err!r}")
            if halted:
                raise RuntimeError(f"Expected trap for {label} ({a:#x}, {b}) but halted cleanly!")

        # 6. Bitwuzla SMT equivalence check vs baseline IR
        t0 = time.perf_counter()
        ir_base = karyo.module_from_ir(base_ir_text, proj.arch, fn_start)
        proof = karyo.smt.verify_equiv(ir_base, ir, fuzz_rounds=64, timeout_ms=5000)
        timings[f"verify_smt_{fn_name}"] = time.perf_counter() - t0
        print(f"[*] Bitwuzla SMT verify_equiv (baseline vs clean): {proof.to_dict()}")

    timings["total"] = time.perf_counter() - t_total
    print("\n--- Stage Timings ---")
    for name, dt in timings.items():
        print(f"  {name:26s}: {dt:.3f}s")


if __name__ == "__main__":
    main()
