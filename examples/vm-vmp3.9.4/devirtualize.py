#!/usr/bin/env python3
"""VMProtect 3.9.4 (x86-64) devirtualizer built using ONLY Karyo's Python API.

Demonstrates end-to-end devirtualization of a VMProtect 3.9.4 x86-64 virtualized
function into clean, `memory(none)` native LLVM IR and a patched native PE binary:
  1. Opens the PE32+ binary in a Karyo workspace and locates the VMP section
     (either `.vmp*` or a randomized non-`.text` executable section) plus `.text`.
  2. Configures `ConcolicExplorer` with VMP 3.9.4's VIP (`rsi`), VM stack/key
     registers (`r10`, `rdi`, `rbx`), and `TwoVal` 2-way branchless `V_JCC` forking.
  3. Verifies the recovered LLVM IR, optionally writes `.ll` / COFF `.obj` / patched PE,
     and optionally runs Unicorn differential equivalence testing against the original binary.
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


def find_vmp_and_native_ranges(
    proj: karyo.Project,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Identify the VMP section(s) and native executable section(s)."""
    internal_ranges: list[tuple[int, int]] = []
    native_ranges: list[tuple[int, int]] = []

    for sec in proj.sections:
        if "x" not in sec.get("perm", ""):
            continue
        lo = sec["va"]
        hi = lo + align(max(sec["virtual_size"], sec["raw_size"]))
        name = sec["name"].lower()
        if name == ".text":
            native_ranges.append((lo, hi))
        else:
            internal_ranges.append((lo, hi))

    if not internal_ranges:
        raise RuntimeError("Could not locate a VMP executable section in the binary.")
    return internal_ranges, native_ranges


LOOP_PRESERVING_OPT_PIPELINE = (
    "cleanup_split_phis,"
    "function(sroa,early-cse,gvn,instcombine<max-iterations=4>,loop-simplify,lcssa,indvars,"
    "instcombine<max-iterations=4>,correlated-propagation,gvn,instcombine<max-iterations=4>,"
    "simplifycfg,dse,adce),"
    "mba_simplify,inferattrs,function-attrs,adce"
)


def build_concolic_config(
    proj: karyo.Project,
    entry_va: int,
    *,
    entry_end_va: int | None = None,
    num_args: int = 1,
    opt_pipeline: str = LOOP_PRESERVING_OPT_PIPELINE,
    internal_ranges: list[tuple[int, int]] | None = None,
    native_ranges: list[tuple[int, int]] | None = None,
) -> karyo.ConcolicConfig:
    """Build the VMP 3.9.4 ConcolicConfig for `entry_va`."""
    if internal_ranges is None or native_ranges is None:
        detected_vm, detected_native = find_vmp_and_native_ranges(proj)
        if internal_ranges is None:
            internal_ranges = detected_vm
        if native_ranges is None:
            native_ranges = detected_native
    resolved_end_va = entry_end_va if entry_end_va is not None else entry_va + 0x62
    return karyo.ConcolicConfig(
        entry_va=entry_va,
        func_name=f"sub_{entry_va:x}",
        num_args=num_args,
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.reg("rsi"),
            track_rsp_in_ranges=internal_ranges,
            hash_call_stack=True,
            key_exprs=tuple(karyo.StateExpr.reg(r) for r in ("r10", "rdi", "rbx")),
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=resolved_end_va,
            internal_ranges=internal_ranges,
            external_ranges=native_ranges,
        ),
        fork_policy=karyo.ForkPolicy(fork_two_val_loads=True),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=50000),
        post_opt=karyo.ConcolicPostOptSpec(pipeline=opt_pipeline),
    )


def devirtualize_function(
    proj: karyo.Project,
    entry_va: int,
    *,
    entry_end_va: int | None = None,
    num_args: int = 1,
    opt_pipeline: str = LOOP_PRESERVING_OPT_PIPELINE,
    internal_ranges: list[tuple[int, int]] | None = None,
    native_ranges: list[tuple[int, int]] | None = None,
    overlay: karyo.OverlayMap | None = None,
) -> karyo.ConcolicResult:
    """Run VMP 3.9.4 concolic devirtualization and commit the verified IR."""
    cfg = build_concolic_config(
        proj,
        entry_va,
        entry_end_va=entry_end_va,
        num_args=num_args,
        opt_pipeline=opt_pipeline,
        internal_ranges=internal_ranges,
        native_ranges=native_ranges,
    )
    with proj.experiment("devirt_vmp39") as exp:
        res = proj.explore_concolic(cfg, overlay=overlay)
        ok, err = res.ir.verify()
        if not ok:
            raise RuntimeError(f"LLVM IR verification failed: {err}")
        exp.commit("vmp39_devirt_ok")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VMProtect 3.9.4 x86-64 devirtualizer using Karyo."
    )
    parser.add_argument("--binary", required=True, type=Path, help="Path to VMP 3.9.4 PE32+ binary")
    parser.add_argument("--func", type=lambda x: int(x, 0), default=0x140001000, help="Target virtualized function VA")
    parser.add_argument("--func-end", type=lambda x: int(x, 0), default=None, help="Optional entry stub end VA")
    parser.add_argument("--num-args", type=int, default=1, help="Number of integer arguments (default: 1)")
    parser.add_argument(
        "--opt-pipeline",
        type=str,
        default=LOOP_PRESERVING_OPT_PIPELINE,
        help="Round-3 LLVM pass pipeline (default preserves loops without unrolling/vectorizing)",
    )
    parser.add_argument("--workspace", type=Path, default=None, help="Path to Karyo workspace directory")
    parser.add_argument("--dump-ir", type=Path, default=None, help="Optional path to write recovered .ll IR")
    parser.add_argument("--emit-obj", type=Path, default=None, help="Optional path to emit COFF .obj")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write patched native PE")
    parser.add_argument("--verify", action="store_true", help="Run Unicorn bit-exact equivalence checks (requires --out)")
    args = parser.parse_args()

    binary_path = args.binary.expanduser().resolve()
    if not binary_path.exists():
        print(f"Error: binary {binary_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    ws_path = args.workspace.resolve() if args.workspace else Path("/tmp/karyo_vmp39_devirt.karyo")
    if ws_path.exists():
        shutil.rmtree(ws_path)

    t0 = time.perf_counter()
    print(f"[*] Creating Karyo workspace at {ws_path} for {binary_path.name}...")
    proj = karyo.create(binary_path, ws_path, discover_functions=False)
    internal_ranges, native_ranges = find_vmp_and_native_ranges(proj)
    print(f"    VM ranges:     {[(hex(a), hex(b)) for a, b in internal_ranges]}")
    print(f"    Native ranges: {[(hex(a), hex(b)) for a, b in native_ranges]}")

    entry_va = args.func
    t_exp = time.perf_counter()
    try:
        res = devirtualize_function(
            proj,
            entry_va,
            entry_end_va=args.func_end,
            num_args=args.num_args,
            opt_pipeline=args.opt_pipeline,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        f"[+] Devirtualized {entry_va:#x} in {time.perf_counter() - t_exp:.2f}s: "
        f"nodes={res.nodes_emitted}, vstates={res.unique_vstates}, "
        f"vm_exits={res.vm_exits}, merge_widens={res.merge_widens}"
    )

    if args.dump_ir:
        args.dump_ir.parent.mkdir(parents=True, exist_ok=True)
        args.dump_ir.write_text(res.ir.text)
        print(f"[+] Wrote LLVM IR to {args.dump_ir}")

    if args.emit_obj:
        args.emit_obj.parent.mkdir(parents=True, exist_ok=True)
        res.ir.emit_coff(args.emit_obj)
        print(f"[+] Wrote COFF object to {args.emit_obj}")

    if args.out:
        out_pe = args.out.expanduser().resolve()
        out_pe.parent.mkdir(parents=True, exist_ok=True)
        rep = proj.patch_binary(out_pe, [res.ir])
        print(
            f"[+] Patched native PE written to {out_pe} "
            f"(.karyo @ {rep.karyo_section_va:#x}, {rep.karyo_section_size} bytes)"
        )

        if args.verify:
            ws_ver = Path("/tmp/karyo_vmp39_verify.karyo")
            if ws_ver.exists():
                shutil.rmtree(ws_ver)
            proj_devirt = karyo.create(out_pe, ws_ver)
            print("[*] Running Unicorn differential verification...")
            for x in (0, 1, 5, 10, 0x12345678):
                r_orig = proj.emulate(entry_va, regs={"rcx": x}, max_insns=2_000_000)
                r_new = proj_devirt.emulate(entry_va, regs={"rcx": x}, max_insns=10_000)
                orig_rax = r_orig.final_regs["rax"]
                new_rax = r_new.final_regs["rax"]
                print(
                    f"    rcx={x:#10x}: orig={orig_rax:#x} ({r_orig.insns_executed:,} insns) | "
                    f"devirt={new_rax:#x} ({r_new.insns_executed} insns) | MATCH={orig_rax == new_rax}"
                )
                if orig_rax != new_rax:
                    print(f"Error: mismatch for rcx={x:#x}!", file=sys.stderr)
                    sys.exit(1)
            print("[+] All Unicorn differential checks passed 100% bit-exactly!")

    print(f"[*] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
