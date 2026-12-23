#!/usr/bin/env python3
"""Generic VM C (x64) devirtualizer built using ONLY Karyo's Python API.

Supports both targeted entry-point devirtualization (`GsDriverEntry` + `DriverEntry`)
and full-binary batch devirtualization (`--all`) across every VM-protected function.

How it works:
  1. Opens the PE32+ binary in a Karyo workspace and locates the VM executable section
     plus native code sections (`.text`, `INIT`, `PAGE`, etc.).
  2. Configures `ConcolicExplorer` with the stack-anchored VIP (`[rbp+0x60]`) and
     `ForkPolicy(fork_on_setcc=True)` so branchless `setcc` virtual conditional branches fork
     natively without patching or mutating the VM section (preserving self-reading MBA constants).
  3. Runs single-function or `explore_concolic_batch` devirtualization, verifies every
     lifted LLVM IR module, and optionally dumps `.ll` files and emits a patched native PE.
"""
from __future__ import annotations

import argparse
import shutil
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


def discover_vm_pdata_functions(
    proj: karyo.Project, vm_lo: int, vm_hi: int
) -> list[karyo.PDataEntry]:
    """Return all `.pdata` entries outside the VM section whose entry jumps into it."""
    out: list[karyo.PDataEntry] = []
    for p in proj.pdata_entries:
        if vm_lo <= p.start_va < vm_hi or p.end_va <= p.start_va:
            continue
        insns = proj.disasm(p.start_va, max_insns=4)
        if insns and insns[0]["mnemonic"] == "jmp" and insns[0]["direct_target"] is not None:
            if vm_lo <= insns[0]["direct_target"] < vm_hi:
                out.append(p)
    return out


def locate_vm_section(proj: karyo.Project, explicit_name: str | None = None) -> dict | None:
    """Locate the executable VM section by explicit name, entry-point jump target, or fallback."""
    if explicit_name is not None:
        return next((s for s in proj.sections if s["name"] == explicit_name), None)

    ep_insns = proj.disasm(proj.entry_point, max_insns=4)
    if ep_insns and ep_insns[0]["mnemonic"] == "jmp" and ep_insns[0]["direct_target"] is not None:
        tgt = ep_insns[0]["direct_target"]
        for s in proj.sections:
            if "x" not in s.get("perm", ""):
                continue
            lo = s["va"]
            hi = lo + align(max(s["virtual_size"], s["raw_size"]))
            if lo <= tgt < hi and s["name"].lower() not in (".text", "init", "page"):
                return s

    for s in proj.sections:
        if "x" in s.get("perm", "") and s["name"].lower() not in (".text", "init", "page"):
            return s
    return None


def pdata_end_for(proj: karyo.Project, va: int, default_size: int = 0x40) -> int:
    for p in proj.pdata_entries:
        if p.start_va <= va < p.end_va:
            return p.end_va
    return va + default_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generic VM C (x64) devirtualizer using Karyo."
    )
    parser.add_argument("--binary", required=True, type=Path, help="Path to input PE/driver binary")
    parser.add_argument("--workspace", type=Path, default=None, help="Path to Karyo workspace directory")
    parser.add_argument("--vm-section", type=str, default=None, help="Optional explicit VM section name")
    parser.add_argument("--all", action="store_true", help="Devirtualize ALL VM-protected .pdata functions in batch")
    parser.add_argument(
        "--driver-entry",
        "--func",
        dest="target_va",
        type=lambda x: int(x, 0),
        default=None,
        help="Target a specific virtualized function VA (default: GsDriverEntry + auto-discovered DriverEntry)",
    )
    parser.add_argument("--no-cobra", action="store_true", help="Skip CoBRA MBA pass (faster in --all batch mode)")
    parser.add_argument("--dump-ir", type=Path, default=None, help="Directory to write recovered .ll IR files")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write patched native PE/.sys binary")
    args = parser.parse_args()

    binary_path = args.binary.expanduser().resolve()
    if not binary_path.exists():
        print(f"Error: binary {binary_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    ws_path = args.workspace.resolve() if args.workspace else Path("/tmp/karyo_vm_c_devirt.karyo")
    if ws_path.exists():
        shutil.rmtree(ws_path)

    t0 = time.perf_counter()
    print(f"[*] Creating Karyo workspace at {ws_path} for {binary_path.name}...")
    proj = karyo.create(binary_path, ws_path)

    vm_sec = locate_vm_section(proj, args.vm_section)
    if vm_sec is None:
        print("Error: no executable VM section found in binary.", file=sys.stderr)
        sys.exit(1)

    vm_lo = vm_sec["va"]
    vm_hi = vm_lo + align(max(vm_sec["virtual_size"], vm_sec["raw_size"]))
    internal_ranges = [(vm_lo, vm_hi)]

    external_ranges: list[tuple[int, int]] = []
    text_range: tuple[int, int] | None = None
    for s in proj.sections:
        if s["name"] == vm_sec["name"]:
            continue
        if "x" in s.get("perm", ""):
            lo = s["va"]
            hi = lo + align(max(s["virtual_size"], s["raw_size"]))
            external_ranges.append((lo, hi))
            if s["name"] == ".text":
                text_range = (lo, hi)

    # Known WDM kernel API arities resolved dynamically via `proj.imports` (no hardcoded VAs).
    wdm_arities: dict[str, int] = {
        "RtlInitUnicodeString": 2,
        "IoCreateDevice": 7,
        "IoRegisterShutdownNotification": 1,
    }
    base_callee_effects: dict[int, karyo.CallEffect] = {}
    for imp in proj.imports:
        arity = wdm_arities.get(imp["name"])
        if arity is not None and imp.get("stub_va"):
            base_callee_effects[int(imp["stub_va"])] = karyo.CallEffect(
                symbol_name=f"__karyo_iat_{imp['name']}",
                arity=arity,
            )

    def make_config(
        va: int,
        name: str,
        num_args: int = 4,
        end_va: int | None = None,
        extra_effects: dict[int, karyo.CallEffect] | None = None,
    ) -> karyo.ConcolicConfig:
        effects = dict(base_callee_effects)
        if extra_effects:
            effects.update(extra_effects)
        return karyo.ConcolicConfig(
            entry_va=va,
            func_name=name,
            num_args=num_args,
            initial_reg_policy="zero",
            node_key=karyo.NodeKeySpec(
                vpc_expr=karyo.StateExpr.reg_mem("rbp", 0x60, 8),
                track_rsp_in_ranges=internal_ranges,
                hash_call_stack=True,
            ),
            call_boundary=karyo.CallBoundarySpec(
                entry_end_va=end_va if end_va is not None else pdata_end_for(proj, va),
                internal_ranges=internal_ranges,
                external_ranges=external_ranges,
                callee_effects=effects,
                stack_out_param_sync_bytes=16,
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=50000, max_node_revisits=16),
            post_opt=karyo.ConcolicPostOptSpec(run_cobra_mba=not args.no_cobra),
            fork_policy=karyo.ForkPolicy(fork_on_setcc=True),
        )

    results: list[tuple[str, int, karyo.ConcolicResult]] = []

    if args.all:
        vm_funcs = discover_vm_pdata_functions(proj, vm_lo, vm_hi)
        print(f"[1] Discovered {len(vm_funcs)} virtualized .pdata functions; starting batch devirtualization...")
        t_batch = time.perf_counter()
        cfgs = [
            make_config(
                p.start_va,
                "GsDriverEntry" if p.start_va == proj.entry_point else f"sub_{p.start_va:x}",
                num_args=2 if p.start_va == proj.entry_point else 4,
                end_va=p.end_va,
            )
            for p in vm_funcs
        ]
        with proj.experiment("devirt_all_vm_c") as exp:
            batch_res = proj.explore_concolic_batch(cfgs)
            clean_cnt = 0
            for p, res in zip(vm_funcs, batch_res):
                ok, err = res.ir.verify()
                if not ok:
                    print(f"Error: IR verification failed on {p.start_va:#x}: {err}", file=sys.stderr)
                    sys.exit(1)
                if res.vm_exits > 0:
                    clean_cnt += 1
                nm = "GsDriverEntry" if p.start_va == proj.entry_point else f"sub_{p.start_va:x}"
                results.append((nm, p.start_va, res))
            exp.commit(f"Devirtualized {len(results)} VM C functions")
        dt_b = time.perf_counter() - t_batch
        print(
            f"[1] Devirtualized and verified {len(results)}/{len(vm_funcs)} functions "
            f"({clean_cnt} with clean exits) in {dt_b:.2f}s ({(dt_b/max(len(results),1))*1000:.1f}ms/fn avg)."
        )
    else:
        with proj.experiment("devirt_vm_c_entry") as exp:
            gs_va = proj.entry_point
            t_gs = time.perf_counter()
            gs_res = proj.explore_concolic(make_config(gs_va, "GsDriverEntry", num_args=2))
            ok, err = gs_res.ir.verify()
            if not ok:
                print(f"Error: GsDriverEntry IR verification failed: {err}", file=sys.stderr)
                sys.exit(1)
            results.append(("GsDriverEntry", gs_va, gs_res))
            print(
                f"[1] GsDriverEntry ({gs_va:#x}) devirtualized in {(time.perf_counter() - t_gs)*1000:.1f}ms: "
                f"{gs_res.unique_vstates} vstates -> {gs_res.ir.metrics.block_count} blocks, "
                f"{gs_res.ir.metrics.insn_count} insns"
            )

            de_va = args.target_va
            if de_va is None and text_range is not None:
                t_lo, t_hi = text_range
                text_targets = [va for va in gs_res.ir.external_call_targets if t_lo <= va < t_hi]
                if text_targets:
                    de_va = text_targets[-1]

            if args.target_va is None and de_va is not None and de_va != gs_va:
                # Re-lift GsDriverEntry with DriverEntry's known 2-arg WDM signature so no
                # unused volatile register clobber intrinsics remain in the entry wrapper.
                gs_effects = {
                    de_va: karyo.CallEffect(symbol_name=f"__karyo_va_{de_va:x}", arity=2),
                }
                gs_res = proj.explore_concolic(
                    make_config(gs_va, "GsDriverEntry", num_args=2, extra_effects=gs_effects)
                )
                ok, err = gs_res.ir.verify()
                if not ok:
                    print(f"Error: GsDriverEntry IR verification failed: {err}", file=sys.stderr)
                    sys.exit(1)
                results[-1] = ("GsDriverEntry", gs_va, gs_res)

            if de_va is not None and de_va != gs_va:
                name = "DriverEntry" if args.target_va is None else f"sub_{de_va:x}"
                t_de = time.perf_counter()
                de_res = proj.explore_concolic(
                    make_config(de_va, name, num_args=2 if args.target_va is None else 4)
                )
                ok, err = de_res.ir.verify()
                if not ok:
                    print(f"Error: {name} IR verification failed: {err}", file=sys.stderr)
                    sys.exit(1)
                results.append((name, de_va, de_res))
                print(
                    f"[2] {name} ({de_va:#x}) devirtualized in {(time.perf_counter() - t_de)*1000:.1f}ms: "
                    f"{de_res.unique_vstates} vstates -> {de_res.ir.metrics.block_count} blocks, "
                    f"{de_res.ir.metrics.insn_count} insns, {de_res.vm_exits} exits"
                )

            exp.commit("Devirtualized VM C entry functions")

        for name, va, res in results:
            print(f"\n================ {name} ({va:#x}) ================")
            print(res.ir.text)

    if args.dump_ir:
        args.dump_ir.mkdir(parents=True, exist_ok=True)
        for name, va, res in results:
            out_ll = args.dump_ir / f"{name}_{va:x}.ll"
            out_ll.write_text(res.ir.text)
        print(f"[*] Wrote {len(results)} LLVM IR files to {args.dump_ir}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        rep = proj.patch_binary(args.out, functions=[r for _, _, r in results])
        print(
            f"[*] Patched {len(results)} functions to {args.out} "
            f"(.karyo @ {rep.karyo_section_va:#x}, {rep.karyo_section_size} bytes)"
        )

    print(f"\n[*] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
