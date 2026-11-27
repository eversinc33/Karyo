"""Agent-friendly JSON CLI for Karyo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import project as karyo
from . import z3 as karyo_z3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="karyo", description="Karyo headless x86/x64 deobfuscation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize workspace from Windows PE binary")
    p_init.add_argument("binary")
    p_init.add_argument("workspace")

    p_triage = sub.add_parser("triage", help="Rank functions by obfuscation score")
    p_triage.add_argument("workspace")
    p_triage.add_argument("--limit", type=int, default=20)

    p_cfg = sub.add_parser("cfg", help="Dump compact CFG outline for function")
    p_cfg.add_argument("workspace")
    p_cfg.add_argument("va")

    p_lift = sub.add_parser("lift", help="Lift function to clean LLVM IR")
    p_lift.add_argument("workspace")
    p_lift.add_argument("va")
    p_lift.add_argument("--passes", default="mem2reg,instcombine,dce")

    p_compile = sub.add_parser("compile", help="Compile lifted function to Windows COFF .obj")
    p_compile.add_argument("workspace")
    p_compile.add_argument("va")
    p_compile.add_argument("out_obj")

    p_patch = sub.add_parser("patch", help="Recompile functions and patch into Windows PE binary")
    p_patch.add_argument("workspace")
    p_patch.add_argument("out_exe")
    p_patch.add_argument("vas", nargs="+")
    p_patch.add_argument("--raw-shim", action="store_true", help="Wrap with GPR-preserving ABI shim")

    p_equiv = sub.add_parser("verify-equiv", help="Prove Z3 equivalence between two workspace refs")
    p_equiv.add_argument("workspace")
    p_equiv.add_argument("va")
    p_equiv.add_argument("from_ref")
    p_equiv.add_argument("to_ref", nargs="?", default="")

    p_rcfg = sub.add_parser("resolve-cfg", help="Run interleaved Z3 indirect-jump CFG recovery")
    p_rcfg.add_argument("workspace")
    p_rcfg.add_argument("va")

    p_devirt = sub.add_parser("devirt", help="Devirtualize custom VM function and optionally patch PE")
    p_devirt.add_argument("workspace")
    p_devirt.add_argument("va")
    p_devirt.add_argument("--vm-ctx", default=None, help="Optional VM context base VA (hex)")
    p_devirt.add_argument("--vm-ctx-size", type=int, default=256)
    p_devirt.add_argument("--out-exe", default=None, help="Optional output patched PE path")

    p_diff = sub.add_parser("diff-test", help="Run Unicorn differential test on patched PE")
    p_diff.add_argument("workspace")
    p_diff.add_argument("va")
    p_diff.add_argument("patched_exe")
    p_diff.add_argument("--vectors", type=int, default=24)

    p_vemu = sub.add_parser("verify-emu", help="Verify staged IR (or patched PE) via relocated-PE emulation")
    p_vemu.add_argument("workspace")
    p_vemu.add_argument("va")
    p_vemu.add_argument("--patched-exe", default=None, help="Optional patched PE path (defaults to in-memory relocated PE from staged IR)")
    p_vemu.add_argument("--arg-str", action="append", default=[], help="String argumentInputCase (repeatable, e.g. for djb2/crc32)")
    p_vemu.add_argument("--arg-int", action="append", default=[], help="Integer argument InputCase (repeatable, decimal or 0x hex)")

    p_cobra = sub.add_parser(
        "cobra-simplify",
        help="Simplify MBA expression string or lifted function IR via Trail of Bits CoBRA + Z3",
    )
    p_cobra.add_argument("--expr", default=None, help="Standalone MBA expression string (e.g. '(x&y)+(x|y)')")
    p_cobra.add_argument("--bitwidth", type=int, default=64, help="Bitwidth (1..64) for --expr mode")
    p_cobra.add_argument("--workspace", "-w", default=None, help="Workspace path for function IR mode")
    p_cobra.add_argument("--va", default=None, help="Function VA (hex or int) for function IR mode")
    p_cobra.add_argument("--no-verify-z3", action="store_true", help="Skip Z3 equivalence proof gate")

    args = parser.parse_args(argv)

    if args.cmd == "cobra-simplify" and args.expr is not None:
        cres = karyo.cobra_simplify(
            args.expr,
            bitwidth=args.bitwidth,
            verify_z3=not args.no_verify_z3,
        )
        print(json.dumps(cres.to_dict(), indent=2))
        return 0 if cres.simplified else 2

    if args.cmd == "cobra-simplify":
        if not args.workspace or not args.va:
            raise SystemExit("cobra-simplify requires either --expr <mba> or both --workspace and --va")
        proj = karyo.open(args.workspace)
        va = int(args.va, 0)
        fn = proj.func(va)
        from . import passes as kpasses

        with proj.experiment(f"cli_cobra_{va:x}") as exp:
            base_ir = fn.load_ir()
            if base_ir is None:
                base_ir = fn.lift(opt_pipeline=kpasses.CLEAN_LIFT_PIPELINE)
            before_m = base_ir.metrics.to_dict()
            work_ir = fn.lift(opt_pipeline=kpasses.CLEAN_LIFT_PIPELINE)
            roots = work_ir.cobra_simplify(verify_z3=not args.no_verify_z3)
            work_ir.run_passes("instcombine,simplifycfg,dce")
            proof = karyo_z3.verify_equiv(base_ir, work_ir, overlay=fn.overlay)
            if not args.no_verify_z3 and not proof.equivalent:
                exp.rollback()
                print(json.dumps({"va": hex(va), "simplified_roots": roots, "proof": proof.to_dict()}, indent=2))
                return 2
            exp.commit(f"CoBRA simplified {roots} MBA roots")
        print(
            json.dumps(
                {
                    "va": hex(va),
                    "simplified_roots": roots,
                    "before": before_m,
                    "after": work_ir.metrics.to_dict(),
                    "proof": proof.to_dict(),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "init":
        proj = karyo.create(args.binary, args.workspace)
        print(
            json.dumps(
                {
                    "workspace": proj.workspace_dir,
                    "arch": proj.arch,
                    "image_base": hex(proj.image_base),
                    "entry_point": hex(proj.entry_point),
                    "functions": len(proj.functions),
                },
                indent=2,
            )
        )
        return 0

    proj = karyo.open(args.workspace)

    if args.cmd == "triage":
        entries = [e.to_dict() for e in proj.triage(limit=args.limit)]
        print(json.dumps(entries, indent=2))
        return 0

    if args.cmd == "cfg":
        va = int(args.va, 0)
        cfg = proj.func(va).cfg()
        print(json.dumps(cfg.outline(), indent=2))
        return 0

    if args.cmd == "lift":
        va = int(args.va, 0)
        ir = proj.func(va).lift(opt_pipeline=args.passes)
        print(ir.text)
        return 0

    if args.cmd == "compile":
        va = int(args.va, 0)
        data = proj.func(va).compile_coff(Path(args.out_obj))
        print(json.dumps({"out_obj": args.out_obj, "bytes": len(data)}, indent=2))
        return 0

    if args.cmd == "patch":
        vas = [int(v, 0) for v in args.vas]
        rep = proj.patch_binary(args.out_exe, vas, use_raw_state_shim=args.raw_shim)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    if args.cmd == "verify-equiv":
        va = int(args.va, 0)
        fn = proj.func(va)
        ir_a = fn.load_ir(args.from_ref)
        ir_b = fn.load_ir(args.to_ref)
        if ir_a is None or ir_b is None:
            raise SystemExit("Missing persisted IR for specified ref(s)")
        proof = karyo_z3.verify_equiv(ir_a, ir_b, overlay=fn.overlay)
        print(json.dumps(proof.to_dict(), indent=2))
        return 0 if proof.equivalent else 2

    if args.cmd == "resolve-cfg":
        va = int(args.va, 0)
        res = proj.func(va).resolve_indirect_jumps()
        out = res.cfg.outline()
        out["iterations"] = res.iterations
        out["resolved_edges"] = {hex(k): [hex(t) for t in v] for k, v in res.resolved_edges.items()}
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "devirt":
        va = int(args.va, 0)
        ctx_va = int(args.vm_ctx, 0) if args.vm_ctx else None
        fn = proj.func(va)
        with proj.experiment(f"cli_devirt_{va:x}") as exp:
            dres = fn.devirtualize(vm_context_va=ctx_va, vm_context_size=args.vm_ctx_size)
            exp.commit(f"Devirtualized {dres.vstates_specialized} virtual states")
        payload = {
            "va": hex(va),
            "vstates_specialized": dres.vstates_specialized,
            "indirect_sites_resolved": dres.indirect_sites_resolved,
            "ir_insns": dres.ir.metrics.insn_count,
            "ir_blocks": dres.ir.metrics.block_count,
        }
        if args.out_exe:
            rep = proj.patch_binary(args.out_exe, [fn])
            payload["patched"] = rep.to_dict()
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "diff-test":
        va = int(args.va, 0)
        dres = proj.differential_test(va, args.patched_exe, num_vectors=args.vectors)
        print(json.dumps(dres.to_dict(), indent=2))
        return 0 if dres.passed else 2

    if args.cmd == "verify-emu":
        va = int(args.va, 0)
        cases = []
        for s in args.arg_str:
            cases.append(karyo.InputCase(args=[s]))
        for n in args.arg_int:
            cases.append(karyo.InputCase(args=[int(n, 0)]))
        dres = proj.func(va).verify_by_emulation(
            candidate=args.patched_exe,
            inputs=cases if cases else None,
        )
        print(json.dumps(dres.to_dict(), indent=2))
        return 0 if dres.passed else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
