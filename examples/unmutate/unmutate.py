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


def _protected_sections(proj: karyo.Project) -> list[tuple[int, int]]:
    return [
        (s["va"], s["va"] + max(s["virtual_size"], s["raw_size"]))
        for s in proj.sections
        if "x" in s.get("perm", "") and s["name"].lower() not in (".text", ".idata", ".karyo")
    ]


def _reads_ecx_before_write(insns: list[dict]) -> bool:
    """Return True if an x86-32 callee prologue reads `ecx` before overwriting it (`thiscall`)."""
    for ins in insns:
        mnem = ins["mnemonic"]
        txt = ins["text"]
        # Split "mnem dst, src" -> check src first, then dst.
        ops = txt[len(mnem):].strip().split(",")
        dst = ops[0].strip() if ops else ""
        src = ",".join(ops[1:]).strip() if len(ops) > 1 else ""
        if mnem == "xor" and dst == src and dst in ("ecx", "cx", "cl", "ch"):
            return False
        if "ecx" in src or "[ecx" in dst or "+ecx" in dst:
            return True
        if mnem in ("mov", "lea", "pop", "movzx", "movsx") and dst == "ecx":
            return False
        if mnem in ("call", "jmp", "ret"):
            break
    return False


def _unmutate_concolic(
    proj: karyo.Project,
    va: int,
    *,
    pipeline: list[passes.PassSpec],
    abi: karyo.FuncAbi | None = None,
    prot_secs: list[tuple[int, int]],
    iat_effects: dict[int, karyo.CallEffect],
    pop_cache: dict[int, karyo.CallEffect | None],
) -> tuple[karyo.Function, karyo.LiftedIR]:
    """Explore and lift a mutated function concolically, inlining outlined gadgets and code caves."""
    def in_prot(addr: int) -> bool:
        return any(lo <= addr < hi for lo, hi in prot_secs)

    def is_mutated_cave(addr: int) -> bool:
        if in_prot(addr):
            return True
        for ins in proj.disasm(addr, max_insns=10):
            if ins["mnemonic"] in ("jmp", "call") and "0x" in ins["text"]:
                try:
                    if in_prot(int(ins["text"].split()[1], 16)):
                        return True
                except ValueError:
                    pass
        return False

    def make_call_hook(discovered_caves: set[int]):
        def on_call(_state, target_va: int):
            if in_prot(target_va):
                return None
            if is_mutated_cave(target_va):
                discovered_caves.add(target_va)
                return None
            if proj.arch != "x86":
                return None
            if target_va in pop_cache:
                return pop_cache[target_va]
            try:
                callee = proj.add_function(target_va, name=f"callee_{target_va:x}")
                ccfg = callee.cfg()
                pops: set[int] = set()
                blks = list(ccfg.blocks.values()) if isinstance(ccfg.blocks, dict) else list(ccfg.blocks)
                for b in blks:
                    for ins in proj.disasm(b.start_va, max_insns=200):
                        if ins["va"] >= b.end_va:
                            break
                        if ins["mnemonic"] == "ret":
                            parts = ins["text"].split()
                            if len(parts) == 1:
                                pops.add(0)
                            elif len(parts) == 2 and parts[1].startswith("0x"):
                                pops.add(int(parts[1], 16))
                if len(pops) == 1:
                    n = next(iter(pops))
                    first = proj.disasm(target_va, max_insns=10)
                    is_this = _reads_ecx_before_write(first)
                    cc = "thiscall" if is_this else ("stdcall" if n > 0 else "cdecl")
                    arity = (n // 4) + (1 if is_this else 0)
                    eff = karyo.CallEffect(
                        symbol_name=f"__karyo_va_{target_va:x}",
                        arity=max(arity, 1 if is_this else 0),
                        stdcall_pop_bytes=n,
                        calling_conv=cc,
                        clobber_writable_image=False,
                        volatile_clobber_policy="zero",
                    )
                    pop_cache[target_va] = eff
                    return eff
            except Exception:
                pass
            pop_cache[target_va] = None
            return None
        return on_call

    stack_base = 0x50000000 if proj.arch == "x86" else 0x5000000F0000
    stack_top = stack_base + 0x10000
    sentinel_va = stack_top + 0xFFF

    extra_caves: set[int] = set()
    iranges: list[tuple[int, int]] = list(prot_secs)
    if not in_prot(va):
        iranges.append((va, va + 0x20))

    dev = None
    for _ in range(3):
        discovered: set[int] = set()
        cfg = karyo.ConcolicConfig(
            entry_va=va,
            func_name=f"unmut_{va:x}",
            fresh_stack=True,
            stack_base=stack_base,
            stack_top=stack_top,
            sentinel_va=sentinel_va,
            initial_reg_policy="zero",
            initial_regs={"cf": 0, "pf": 0, "af": 0, "zf": 0, "sf": 0, "of": 0, "df": 0},
            abi=abi,
            memory=karyo.ConcolicMemorySpec(
                writable_image="unknown",
                symbolic_store_invalidates_stack=False,
                arenas=[karyo.MemoryArena("stack", stack_base, 0x10000, thread_private=True)],
            ),
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=iranges,
                callee_effects=dict(iat_effects),
                auto_inline_max_insns=64,
                auto_noop_security_cookie=True,
                speculative_indirect_tail_calls=True,
                volatile_clobber_policy="zero",
                custom_call_fn=make_call_hook(discovered),
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=10000, max_node_revisits=16, max_node_splits=64),
            indirect=karyo.ConcolicIndirectSpec(finite_domain=True, max_rounds=16, use_smt=False),
            post_opt=karyo.ConcolicPostOptSpec(level="full"),
        )
        dev = proj.explore_concolic(cfg)
        new_caves = discovered - extra_caves
        if not new_caves:
            break
        extra_caves |= new_caves
        for c in sorted(new_caves):
            iranges.append((c, c + 0x60))

    assert dev is not None
    ir = dev.ir
    concolic_cleanup = [
        passes.ForwardAllocaLoads,
        passes.DeadAllocaStores,
        passes.PruneDeadClobberRanges,
        passes.ScalarizeAllocas(assume_isolated_slots=True),
        passes.CompactStackFrame,
        passes.SROA,
        passes.EarlyCSE,
        passes.DSE,
        passes.DeadAlloca,
        passes.SimplifyCFG,
    ] + pipeline + [passes.DeadAllocaStores, passes.CompactStackFrame, passes.DeadAlloca]
    ir.run_passes(concolic_cleanup)
    ok, err = ir.verify()
    if not ok:
        raise RuntimeError(f"Concolic LLVM IR verification failed at {va:#x}: {err}")
    if proj.arch == "x86" and any(
        "call i32 %" in line or "call void %" in line for line in ir.text.splitlines()
    ):
        raise RuntimeError(
            f"x86-32 indirect call with unknown calling convention/stack-pop at {va:#x} (refusing unsound patch)"
        )
    fn = proj.add_function(va, name=f"unmut_{va:x}")
    fn.replace_ir(ir)
    return fn, ir


def unmutate_function(
    proj: karyo.Project,
    va: int,
    *,
    pipeline: list[passes.PassSpec],
    raw_state_abi: bool = False,
    resolve_indirect: bool = False,
    use_concolic: bool = False,
    abi: karyo.FuncAbi | None = None,
    prot_secs: list[tuple[int, int]] | None = None,
    iat_effects: dict[int, karyo.CallEffect] | None = None,
    pop_cache: dict[int, karyo.CallEffect | None] | None = None,
) -> tuple[karyo.Function, karyo.LiftedIR, int, str]:
    """Explore CFG, lift to LLVM IR, and run deobfuscation passes on one mutated function."""
    fn = proj.add_function(va, name=f"unmut_{va:x}")
    cfg = fn.cfg()
    cfg_blocks = len(cfg.blocks)
    p_secs = prot_secs if prot_secs is not None else _protected_sections(proj)
    iat_fx = iat_effects if iat_effects is not None else {}
    p_cache = pop_cache if pop_cache is not None else {}

    if use_concolic:
        fn, ir = _unmutate_concolic(
            proj, va, pipeline=pipeline, abi=abi,
            prot_secs=p_secs, iat_effects=iat_fx, pop_cache=p_cache,
        )
        return fn, ir, cfg_blocks, "concolic"

    if resolve_indirect or cfg.unresolved_indirect_blocks:
        res = fn.resolve_indirect_jumps(opt_pipeline=pipeline)
        ir = res.ir
        fn.replace_ir(ir)
    else:
        ir = fn.lift(opt_pipeline=pipeline, raw_state_abi=raw_state_abi, abi=abi)

    ok, err = ir.verify()
    if not ok:
        raise RuntimeError(f"LLVM IR verification failed at {va:#x}: {err}")

    # Auto-fallback to concolic exploration when static lifting hits outlined call gadgets
    # inside a protected section (manifesting as live `clobber_reg` / `unexplored` intrinsics).
    ir_txt = ir.text
    if (
        not raw_state_abi
        and p_secs
        and ("@karyo.intrinsic.clobber_reg" in ir_txt or "@karyo.intrinsic.unexplored" in ir_txt)
    ):
        try:
            c_fn, c_ir = _unmutate_concolic(
                proj, va, pipeline=pipeline, abi=abi,
                prot_secs=p_secs, iat_effects=iat_fx, pop_cache=p_cache,
            )
            return c_fn, c_ir, cfg_blocks, "concolic"
        except Exception:
            pass

    return fn, ir, cfg_blocks, "static"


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
    parser.add_argument(
        "--concolic",
        action="store_true",
        help="Use concolic exploration (auto-inlines outlined mutation gadgets & code caves; also used as automatic fallback)",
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

    prot_secs = _protected_sections(proj)
    iat_effects = proj.iat_callee_effects() if hasattr(proj, "iat_callee_effects") else {}
    pop_cache: dict[int, karyo.CallEffect | None] = {}

    cleaned: list[tuple[int, karyo.Function, karyo.LiftedIR]] = []
    with proj.experiment("unmutate") as exp:
        for va in target_vas:
            t_fn = time.perf_counter()
            try:
                fn, ir, cfg_blks, mode = unmutate_function(
                    proj,
                    va,
                    pipeline=pipeline,
                    raw_state_abi=args.raw_state,
                    resolve_indirect=args.resolve_indirect,
                    use_concolic=args.concolic,
                    abi=explicit_abi,
                    prot_secs=prot_secs,
                    iat_effects=iat_effects,
                    pop_cache=pop_cache,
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
                    print(f"  [!] {va:#x} [{mode}]: lifted ({ir.metrics.block_count} blks) but not COFF-ready ({msg})")
                    continue

            dt_ms = (time.perf_counter() - t_fn) * 1000.0
            print(
                f"  [+] {va:#x} [{mode}]: cfg={cfg_blks:3d} blks -> "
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
