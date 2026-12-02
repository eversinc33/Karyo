#!/usr/bin/env python3
"""EasyAntiCheat (EAC) x64 DriverEntry devirtualizer built using ONLY Karyo's Python API.

How it works:
  1. Opens the EAC PE32+ kernel driver in a Karyo workspace and locates `.text` plus
     EAC's nameless executable VM section(s).
  2. Uses `CallBoundarySpec.custom_call_fn` to distinguish real subfunction calls in `.text`
     (`.pdata` entries or `jmp <vm_section>` thunks) from EAC's inline VM handler continuations
     scattered inside `.text`.
  3. Configures `ConcolicExplorer` with EAC's `r12`-anchored VM context:
       - `vpc_expr = [r12 + 0x190]` (VM dispatch key / virtual PC)
       - `key_exprs = ([r12 + 0x198], [r12 + 0x199])` (return addresses of EAC's shared
         `VM_READ_*_SAFE` / `VM_WRITE_*_SAFE` memory helpers)
       - `dispatcher_stack_window = 16` (disambiguates callers of EAC's shared context
         save/restore helpers)
  4. Runs concolic exploration + O2 clone indirect-jump recovery, verifies the resulting
     LLVM IR module, and optionally writes `.ll`, COFF `.obj`, or a patched `.sys` binary.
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


def find_driver_entry_va(proj: karyo.Project) -> int:
    """Locate DriverEntry called from GsDriverEntry (the PE EntryPoint)."""
    calls = [
        insn["direct_target"]
        for insn in proj.disasm(proj.entry_point, max_insns=20)
        if insn["is_call"] and insn["direct_target"] is not None
    ]
    # GsDriverEntry calls __security_init_cookie first, then DriverEntry.
    return calls[-1] if calls else proj.entry_point


def find_exec_sections(
    proj: karyo.Project,
) -> tuple[tuple[int, int], tuple[int, int], list[tuple[int, int]]]:
    """Return (.text range, primary VM section range, all executable ranges)."""
    text_range: tuple[int, int] | None = None
    vm_candidates: list[tuple[int, int]] = []
    all_exec: list[tuple[int, int]] = []

    for sec in proj.sections:
        if "x" not in sec.get("perm", ""):
            continue
        lo = sec["va"]
        hi = lo + align(max(sec["virtual_size"], sec["raw_size"]))
        all_exec.append((lo, hi))
        if sec["name"].lower() == ".text":
            text_range = (lo, hi)
        else:
            vm_candidates.append((lo, hi))

    if text_range is None or not vm_candidates:
        raise RuntimeError("Could not locate .text and EAC VM executable section(s).")
    # Largest non-.text executable section is the primary EAC VM section.
    primary_vm = max(vm_candidates, key=lambda r: r[1] - r[0])
    return text_range, primary_vm, all_exec


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EasyAntiCheat (EAC) x64 DriverEntry devirtualizer using Karyo."
    )
    parser.add_argument("--binary", required=True, type=Path, help="Path to EAC PE32+ driver binary")
    parser.add_argument(
        "--func",
        type=lambda x: int(x, 0),
        default=None,
        help="Target function VA (default: auto-discovered DriverEntry from GsDriverEntry)",
    )
    parser.add_argument("--num-args", type=int, default=2, help="Number of integer arguments (default: 2)")
    parser.add_argument("--workspace", type=Path, default=None, help="Path to Karyo workspace directory")
    parser.add_argument("--dump-ir", type=Path, default=None, help="Optional path to write recovered .ll IR")
    parser.add_argument("--emit-obj", type=Path, default=None, help="Optional path to emit COFF .obj")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write patched .sys PE")
    args = parser.parse_args()

    binary_path = args.binary.expanduser().resolve()
    if not binary_path.exists():
        print(f"Error: binary {binary_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    ws_path = args.workspace.resolve() if args.workspace else Path("/tmp/karyo_eac_devirt.karyo")
    if ws_path.exists():
        shutil.rmtree(ws_path)

    t0 = time.perf_counter()
    print(f"[*] Creating Karyo workspace at {ws_path} for {binary_path.name}...")
    proj = karyo.create(binary_path, ws_path)

    (text_lo, text_hi), (vm_lo, vm_hi), all_exec = find_exec_sections(proj)
    entry_va = args.func if args.func is not None else find_driver_entry_va(proj)
    print(f"    Target func:   {entry_va:#x}")
    print(f"    .text range:   [{text_lo:#x}, {text_hi:#x})")
    print(f"    Primary VM:    [{vm_lo:#x}, {vm_hi:#x})")

    pdata_starts = {pd.start_va for pd in proj.pdata_entries}
    sub_cache: dict[int, bool] = {}

    def is_external_sub(va: int) -> bool:
        if va == entry_va or not (text_lo <= va < text_hi):
            return False
        cached = sub_cache.get(va)
        if cached is not None:
            return cached
        if va in pdata_starts:
            sub_cache[va] = True
            return True
        insns = proj.disasm(va, max_insns=1)
        res = bool(
            insns
            and insns[0]["mnemonic"] == "jmp"
            and insns[0]["direct_target"] is not None
            and vm_lo <= insns[0]["direct_target"] < vm_hi
        )
        sub_cache[va] = res
        return res

    def call_boundary_fn(state: karyo.ConcolicStateView, target_va: int):
        if is_external_sub(target_va):
            return (f"sub_{target_va:x}", 4)
        return None

    cfg = karyo.ConcolicConfig(
        entry_va=entry_va,
        func_name="DriverEntry" if args.func is None else f"sub_{entry_va:x}",
        num_args=args.num_args,
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.reg_mem("r12", 0x190, 8),
            track_rsp_in_ranges=all_exec,
            hash_tos_in_vm_ranges=True,
            key_exprs=(
                karyo.StateExpr.reg_mem("r12", 0x198, 8),
                karyo.StateExpr.reg_mem("r12", 0x199, 8),
            ),
            dispatcher_ranges=all_exec,
            dispatcher_stack_window=16,
            dispatcher_stack_value_ranges=all_exec,
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_va=entry_va,
            entry_end_va=entry_va + 5,
            vm_ranges=all_exec,
            native_call_ranges=(),
            custom_call_fn=call_boundary_fn,
        ),
        max_nodes=50000,
        optimize=True,
    )

    t_exp = time.perf_counter()
    with proj.experiment("devirt_eac_driver_entry") as exp:
        res = proj.explore_concolic(cfg)
        ok, err = res.ir.verify()
        if not ok:
            print(f"Error: LLVM IR verification failed: {err}", file=sys.stderr)
            sys.exit(1)
        exp.commit("eac_driver_entry_ok")

    ir_text = res.ir.text
    ir_lines = ir_text.splitlines()
    rem_ji = sum(1 for ln in ir_lines if "karyo.jump_indirect(" in ln and "declare" not in ln)
    calls = sorted({ln.split("@")[1].split("(")[0] for ln in ir_lines if "call i64 @sub_" in ln})

    print(
        f"[+] Explored {entry_va:#x} in {time.perf_counter() - t_exp:.2f}s: "
        f"nodes={res.nodes_emitted}, vstates={res.unique_vstates}, "
        f"ext_calls={res.external_calls}, vm_exits={res.vm_exits}, "
        f"remaining_jump_indirect={rem_ji}"
    )
    print(f"    Recovered subfunction calls ({len(calls)}): {', '.join(calls)}")

    if args.dump_ir:
        args.dump_ir.parent.mkdir(parents=True, exist_ok=True)
        args.dump_ir.write_text(ir_text)
        print(f"[+] Wrote LLVM IR ({len(ir_lines)} lines) to {args.dump_ir}")

    if args.emit_obj:
        args.emit_obj.parent.mkdir(parents=True, exist_ok=True)
        res.ir.emit_coff(args.emit_obj)
        print(f"[+] Wrote COFF object to {args.emit_obj}")

    if args.out:
        out_pe = args.out.expanduser().resolve()
        out_pe.parent.mkdir(parents=True, exist_ok=True)
        rep = proj.patch_binary(out_pe, [res.ir])
        print(
            f"[+] Patched PE written to {out_pe} "
            f"(.karyo @ {rep.karyo_section_va:#x}, {rep.karyo_section_size} bytes)"
        )

    print(f"[*] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
