#!/usr/bin/env python3
"""Generic x86 / x86-64 code mutation remover built with Karyo.

Intended workflow for reverse engineers analyzing unpacked Windows binaries
protected with native code mutation / junk-instruction obfuscation:
  1. Unpack the binary and rebuild imports (if packed).
  2. Run `unmutate.py` on target mutated function VAs (or with `--auto`) to
     explore each function's CFG, lift to LLVM IR, optimize away mutation
     junk, and patch clean native code back into a new PE for IDA/Hex-Rays.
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
from karyo import passes

MUTATION_JUNK_MNEMS = frozenset({
    "cmc", "clc", "stc", "lahf", "sahf", "bt", "btc", "bts", "btr",
    "bswap", "rcl", "rcr", "cwde", "cdqe", "cbw", "xchg", "shld", "shrd",
    "ror", "rol",
})


def find_mutated_functions(proj: karyo.Project, limit: int) -> list[int]:
    """Heuristically locate mutated native function entries in executable sections."""
    target_secs = [
        (s["va"], s["va"] + max(s["virtual_size"], s["raw_size"]))
        for s in proj.sections
        if "x" in s.get("perm", "") and s["name"].lower() not in (".text", ".idata", ".karyo")
    ]
    if not target_secs:
        target_secs = [
            (s["va"], s["va"] + max(s["virtual_size"], s["raw_size"]))
            for s in proj.sections
            if "x" in s.get("perm", "")
        ]

    candidates: list[int] = []
    if proj.arch == "x86_64" and proj.pdata_entries:
        for p in proj.pdata_entries:
            sz = p.end_va - p.start_va
            if not (0x20 <= sz <= 0x4000):
                continue
            if not any(lo <= p.start_va < hi for lo, hi in target_secs):
                continue
            # Skip chained UNWIND_INFO function chunks (UNW_FLAG_CHAININFO = 0x04).
            unwind_hdr = proj.overlay.read(p.unwind_va, 1)
            if unwind_hdr and ((unwind_hdr[0] >> 3) & 0x04):
                continue
            insns = proj.disasm(p.start_va, max_insns=30)
            if len(insns) < 4 or insns[0]["mnemonic"] == "int3":
                continue
            # Skip push+call dispatcher trampolines.
            if insns[0]["mnemonic"] == "push" and insns[1]["mnemonic"] == "call":
                continue
            junk = sum(1 for ins in insns if ins["mnemonic"] in MUTATION_JUNK_MNEMS)
            if junk >= 2:
                candidates.append(p.start_va)
    else:
        # x86-32: scan executable sections for mutated `push ebp; <junk>; mov ebp, esp` prologues.
        for lo, hi in target_secs:
            for mov_va in proj.find_bytes(b"\x8b\xec", va_range=(lo, hi)):
                if proj.overlay.read(mov_va - 1, 1) == b"\x55":
                    continue
                window = proj.overlay.read(max(lo, mov_va - 24), mov_va - max(lo, mov_va - 24)) or b""
                idx = window.rfind(b"\x55")
                if idx < 0:
                    continue
                start_va = max(lo, mov_va - 24) + idx
                insns = proj.disasm(start_va, max_insns=10)
                if (
                    len(insns) >= 3
                    and insns[0]["text"] == "push ebp"
                    and any(ins["text"] == "mov ebp, esp" for ins in insns[1:8])
                ):
                    candidates.append(start_va)

    return candidates[:limit] if limit > 0 else candidates


def unmutate_function(
    proj: karyo.Project,
    va: int,
    *,
    pipeline: list[passes.PassSpec],
    raw_state_abi: bool = False,
    resolve_indirect: bool = False,
    abi: karyo.FuncAbi | None = None,
) -> tuple[karyo.Function, karyo.LiftedIR, int]:
    """Explore CFG, lift to LLVM IR, and run deobfuscation passes on one mutated function."""
    fn = proj.add_function(va, name=f"unmut_{va:x}")
    cfg = fn.cfg()
    cfg_blocks = len(cfg.blocks)

    if resolve_indirect or cfg.unresolved_indirect_blocks:
        res = fn.resolve_indirect_jumps(opt_pipeline=pipeline)
        ir = res.ir
        fn.replace_ir(ir)
    else:
        ir = fn.lift(opt_pipeline=pipeline, raw_state_abi=raw_state_abi, abi=abi)

    ok, err = ir.verify()
    if not ok:
        raise RuntimeError(f"LLVM IR verification failed at {va:#x}: {err}")
    return fn, ir, cfg_blocks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generic x86 / x86-64 code mutation remover using Karyo."
    )
    parser.add_argument("--binary", required=True, type=Path, help="Path to unpacked PE binary")
    parser.add_argument(
        "--func",
        type=lambda x: int(x, 0),
        nargs="+",
        default=None,
        help="Target mutated function VA(s) to unmutate (e.g. 0x1406158ca 0x140615a88)",
    )
    parser.add_argument(
        "--auto",
        type=int,
        nargs="?",
        const=10,
        default=None,
        help="Auto-discover up to N mutated functions when --func is omitted (default N=10)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output path for patched PE binary")
    parser.add_argument("--dump-ir", type=Path, default=None, help="Directory to dump cleaned .ll IR files")
    parser.add_argument("--workspace", type=Path, default=None, help="Karyo workspace directory")
    parser.add_argument(
        "--raw-state",
        action="store_true",
        help="Lift with raw GPR state ABI + Zydis shim (for x86-32 LTCG / custom register calling conventions)",
    )
    parser.add_argument(
        "--abi",
        choices=("cdecl", "stdcall", "fastcall", "thiscall"),
        default=None,
        help="Explicit x86 calling convention (optional)",
    )
    parser.add_argument(
        "--num-args",
        type=int,
        default=4,
        help="Number of GPR arguments when --abi is specified (default: 4)",
    )
    parser.add_argument(
        "--smt",
        action="store_true",
        help="Use DEOBF_SMT_PIPELINE (Bitwuzla + CoBRA) instead of DEOBF_STANDARD_PIPELINE",
    )
    parser.add_argument(
        "--resolve-indirect",
        action="store_true",
        help="Run iterative indirect-jump CFG recovery before lifting",
    )
    args = parser.parse_args()

    if not args.func and args.auto is None:
        parser.error("Specify --func <va> [...] or --auto [N].")

    binary_path = args.binary.expanduser().resolve()
    if not binary_path.exists():
        print(f"Error: binary not found: {binary_path}", file=sys.stderr)
        sys.exit(1)

    ws_path = (
        args.workspace.expanduser().resolve()
        if args.workspace
        else Path(f"/tmp/karyo_unmutate_{binary_path.stem}.karyo")
    )
    if ws_path.exists():
        shutil.rmtree(ws_path)

    t0 = time.perf_counter()
    print(f"[*] Opening {binary_path.name} (workspace: {ws_path})")
    proj = karyo.create(binary_path, ws_path, discover_functions=False)
    print(f"    arch={proj.arch}, image_base={proj.image_base:#x}, imports={len(proj.imports)}")

    target_vas = list(args.func) if args.func else find_mutated_functions(proj, args.auto or 10)
    if not target_vas:
        print("Error: no mutated function candidates found.", file=sys.stderr)
        sys.exit(1)

    base_pipeline = list(passes.DEOBF_SMT_PIPELINE if args.smt else passes.DEOBF_STANDARD_PIPELINE)
    pipeline = base_pipeline + [
        passes.StripDeadTiming,
        passes.PassSpec("default<Oz>"),
        passes.FlagCompareFold,
        passes.BranchCondProp,
        passes.FiniteSetProp,
        passes.PassSpec("bdce"),
        passes.InstCombine,
        passes.SimplifyCFG,
        passes.ADCE,
    ]

    explicit_abi = (
        karyo.FuncAbi(calling_conv=args.abi, params=["gpr"] * args.num_args, ret="gpr")
        if args.abi and not args.raw_state
        else None
    )

    cleaned: list[tuple[int, karyo.Function, karyo.LiftedIR]] = []
    with proj.experiment("unmutate") as exp:
        for va in target_vas:
            t_fn = time.perf_counter()
            try:
                fn, ir, cfg_blks = unmutate_function(
                    proj,
                    va,
                    pipeline=pipeline,
                    raw_state_abi=args.raw_state,
                    resolve_indirect=args.resolve_indirect,
                    abi=explicit_abi,
                )
            except Exception as exc:
                print(f"  [!] {va:#x}: skipped ({exc})")
                continue

            # Pre-check COFF compilability when patching is requested so one incomplete function
            # doesn't abort a batch run.
            if args.out is not None:
                try:
                    ir.emit_coff()
                except Exception as exc:
                    msg = str(exc).splitlines()[0]
                    print(f"  [!] {va:#x}: lifted ({ir.metrics.block_count} blks) but not COFF-ready ({msg})")
                    continue

            dt_ms = (time.perf_counter() - t_fn) * 1000.0
            print(
                f"  [+] {va:#x}: cfg={cfg_blks:3d} blks -> "
                f"ir={ir.metrics.block_count:3d} blks, {ir.metrics.insn_count:4d} insns ({dt_ms:.1f}ms)"
            )
            cleaned.append((va, fn, ir))

        if not cleaned:
            print("Error: no functions were cleanly unmutated.", file=sys.stderr)
            sys.exit(1)
        exp.commit(f"Unmutated {len(cleaned)} function(s)")

    if args.dump_ir:
        args.dump_ir.mkdir(parents=True, exist_ok=True)
        for va, _, ir in cleaned:
            (args.dump_ir / f"unmut_{va:x}.ll").write_text(ir.text)
        print(f"[*] Wrote {len(cleaned)} LLVM IR file(s) to {args.dump_ir}")

    if args.out:
        out_path = args.out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = proj.patch_binary(
            out_path,
            functions=[fn for _, fn, _ in cleaned],
            use_raw_state_shim=args.raw_state,
        )
        rep = report.to_dict()
        print(
            f"[+] Patched {len(cleaned)} function(s) to {out_path} "
            f"(.karyo @ {rep['karyo_section_va']}, {rep['karyo_section_size']} bytes):"
        )
        for info in rep["functions"]:
            print(
                f"    {info['original_va']} -> body={info['injected_code_va']} "
                f"(detour={info['detour_target_va']}, size={info['code_size']}B, "
                f"relocs={info['relocations_applied']})"
            )

    print(f"[*] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
