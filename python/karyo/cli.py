"""Agent-friendly JSON CLI for Karyo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import project as karyo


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

    args = parser.parse_args(argv)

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

    return 1


if __name__ == "__main__":
    sys.exit(main())
