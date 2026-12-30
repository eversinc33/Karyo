#!/usr/bin/env python3
"""Generic x86 / x86-64 code mutation remover built with Karyo.

Workflow for reverse engineers analyzing unpacked Windows binaries with native
code mutation / junk-instruction obfuscation:
  1. Unpack the binary and rebuild imports (if packed).
  2. Run `unmutate.py` on target function VAs (`--func`) or with `--auto` to
     explore each function, lift to LLVM IR, optimize away mutation junk, and
     patch clean native code back into a new PE for IDA/Hex-Rays.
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
from karyo import passes

MUTATION_JUNK_MNEMS = frozenset({
    "cmc", "clc", "stc", "lahf", "sahf", "bt", "btc", "bts", "btr",
    "bswap", "rcl", "rcr", "cwde", "cdqe", "cbw", "xchg", "shld", "shrd",
    "ror", "rol",
})

CONCOLIC_PRE_PASSES = [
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
]
CONCOLIC_POST_PASSES = [
    passes.DeadAllocaStores,
    passes.CompactStackFrame,
    passes.DeadAlloca,
]


def _secondary_exec_sections(proj: karyo.Project) -> list[tuple[int, int]]:
    return [
        (s["va"], s["va"] + max(s["virtual_size"], s["raw_size"]))
        for s in proj.sections
        if "x" in s.get("perm", "") and s["name"].lower() not in (".text", ".idata", ".karyo")
    ]


def find_mutated_functions(proj: karyo.Project, limit: int) -> list[int]:
    """Heuristically locate mutated native function entries in executable sections."""
    prot_secs = _secondary_exec_sections(proj)
    target_secs = prot_secs or [
        (s["va"], s["va"] + max(s["virtual_size"], s["raw_size"]))
        for s in proj.sections
        if "x" in s.get("perm", "")
    ]
    candidates: list[int] = []
    if proj.arch == "x86_64" and proj.pdata_entries:
        for p in proj.pdata_entries:
            if not (0x20 <= p.end_va - p.start_va <= 0x4000):
                continue
            if not any(lo <= p.start_va < hi for lo, hi in target_secs):
                continue
            unwind_hdr = proj.overlay.read(p.unwind_va, 1)
            if unwind_hdr and ((unwind_hdr[0] >> 3) & 0x04):
                continue
            insns = proj.disasm(p.start_va, max_insns=30)
            if len(insns) < 4 or insns[0]["mnemonic"] == "int3":
                continue
            if insns[0]["mnemonic"] == "push" and insns[1]["mnemonic"] == "call":
                continue
            if sum(1 for ins in insns if ins["mnemonic"] in MUTATION_JUNK_MNEMS) >= 2:
                candidates.append(p.start_va)
    else:
        text_sec = next((s for s in proj.sections if s["name"].lower() == ".text"), None)
        if text_sec is not None and prot_secs:
            t_lo = text_sec["va"]
            t_hi = t_lo + max(text_sec["virtual_size"], text_sec["raw_size"])
            tdata = proj.overlay.read(t_lo, t_hi - t_lo) or b""
            idx = 0
            while (idx := tdata.find(b"\xe9", idx)) >= 0 and idx + 5 <= len(tdata):
                va = t_lo + idx
                tgt = (va + 5 + struct.unpack_from("<i", tdata, idx + 1)[0]) & 0xFFFFFFFF
                prev = tdata[idx - 1] if idx > 0 else 0xCC
                is_ret_n = idx >= 3 and tdata[idx - 3] == 0xC2 and tdata[idx - 1] == 0x00
                if (va & 0xF) == 0 and (prev in (0xCC, 0x90, 0xC3) or is_ret_n):
                    if any(lo <= tgt < hi for lo, hi in prot_secs):
                        insns = proj.disasm(tgt, max_insns=4)
                        if not (
                            len(insns) >= 2
                            and insns[0]["mnemonic"] == "push"
                            and insns[1]["mnemonic"] == "call"
                            and insns[0]["operands"]
                            and insns[0]["operands"][0].get("type") == "imm"
                        ):
                            candidates.append(va)
                idx += 1
        if not candidates:
            for lo, hi in target_secs:
                for mov_va in proj.find_bytes(b"\x8b\xec", va_range=(lo, hi)):
                    if proj.overlay.read(mov_va - 1, 1) == b"\x55":
                        continue
                    win_lo = max(lo, mov_va - 24)
                    idx = (proj.overlay.read(win_lo, mov_va - win_lo) or b"").rfind(b"\x55")
                    if idx >= 0:
                        insns = proj.disasm(win_lo + idx, max_insns=10)
                        if (
                            len(insns) >= 3
                            and insns[0]["text"] == "push ebp"
                            and any(ins["text"] == "mov ebp, esp" for ins in insns[1:8])
                        ):
                            candidates.append(win_lo + idx)
    return candidates[:limit] if limit > 0 else candidates


def _unmutate_concolic(
    proj: karyo.Project,
    va: int,
    *,
    pipeline: list[passes.PassSpec],
    abi: karyo.FuncAbi | None,
    only_sound: bool,
    prot_secs: list[tuple[int, int]],
    iat_effects: dict[int, karyo.CallEffect],
    summary_cache: dict[int, karyo.FunctionSummary],
) -> tuple[karyo.Function, karyo.LiftedIR, str]:
    """Explore and lift a mutated function concolically using `Project.summarize_function`."""
    def in_prot(addr: int) -> bool:
        return any(lo <= addr < hi for lo, hi in prot_secs)

    def is_code_cave(addr: int) -> bool:
        for ins in proj.disasm(addr, max_insns=20):
            if ins["is_ret"] or ins["mnemonic"] in ("int3", "ud2", "hlt"):
                break
            tgt = ins["direct_target"]
            if ins["is_branch"] and tgt is not None and in_prot(tgt):
                return True
        return False

    stack_base = 0x50000000 if proj.arch == "x86" else 0x5000000F0000
    stack_top = stack_base + 0x10000
    sentinel_va = stack_top + 0xFFF

    iranges: list[tuple[int, int]] = list(prot_secs)
    if not in_prot(va):
        iranges.append((va, va + 0x20))
    known_caves: set[int] = set()

    dev = None
    used_default_ind = False
    for _ in range(4):
        discovered_caves: set[int] = set()
        frame_sp: int | None = None
        used_default_ind = False

        def on_call(state, target_va: int):
            nonlocal frame_sp, used_default_ind
            if target_va == 0:
                if proj.arch != "x86":
                    return None
                esp = state.reg("esp")
                ret_va = state.mem(esp, 4) if esp is not None else None
                if esp is None or ret_va is None or ret_va == sentinel_va:
                    return None
                if frame_sp is not None:
                    pop = frame_sp - (esp + 4)
                    if 0 <= pop <= 0x20 and (pop % 4) == 0:
                        return karyo.CallEffect(
                            symbol_name="", arity=1 + (pop // 4), stdcall_pop_bytes=pop,
                            calling_conv="thiscall", volatile_clobber_policy="zero",
                        )
                used_default_ind = True
                if only_sound:
                    return None
                return karyo.CallEffect(
                    symbol_name="", arity=-1, stdcall_pop_bytes=0,
                    calling_conv="cdecl", volatile_clobber_policy="zero",
                )

            if any(lo <= target_va < hi for lo, hi in iranges):
                return None
            if is_code_cave(target_va):
                discovered_caves.add(target_va)
                return None
            if proj.arch != "x86":
                return None
            summary = summary_cache.get(target_va)
            if summary is None:
                summary = proj.summarize_function(target_va, max_blocks=256)
                summary_cache[target_va] = summary
            if summary.is_chkstk_probe:
                discovered_caves.add(target_va)
                return None
            eff = summary.to_call_effect(
                volatile_clobber_policy="zero", allow_observed_pop=not only_sound,
            )
            if eff is not None and eff.calling_conv in ("thiscall", "stdcall"):
                esp = state.reg("esp")
                if esp is not None:
                    post_sp = esp + 4 + eff.stdcall_pop_bytes
                    if stack_base <= post_sp <= stack_top:
                        frame_sp = post_sp if frame_sp is None else min(frame_sp, post_sp)
            return eff

        cfg = karyo.ConcolicConfig(
            entry_va=va, func_name=f"unmut_{va:x}", fresh_stack=True,
            stack_base=stack_base, stack_top=stack_top, sentinel_va=sentinel_va,
            initial_reg_policy="zero",
            initial_regs={"cf": 0, "pf": 0, "af": 0, "zf": 0, "sf": 0, "of": 0, "df": 0},
            abi=abi,
            memory=karyo.ConcolicMemorySpec(writable_image="unknown", symbolic_store_invalidates_stack=False),
            call_boundary=karyo.CallBoundarySpec(
                internal_ranges=iranges, callee_effects=dict(iat_effects),
                auto_inline_max_insns=64, auto_noop_security_cookie=True,
                speculative_indirect_tail_calls=True, volatile_clobber_policy="zero",
                custom_call_fn=on_call,
            ),
            budgets=karyo.ConcolicBudgetSpec(max_nodes=8000, max_node_revisits=16, max_node_splits=48),
            indirect=karyo.ConcolicIndirectSpec(finite_domain=True, max_rounds=8, use_smt=False),
            post_opt=karyo.ConcolicPostOptSpec(level="full"),
        )
        dev = proj.explore_concolic(cfg)
        new_caves = discovered_caves - known_caves
        if not new_caves:
            break
        known_caves |= new_caves
        for c in sorted(new_caves):
            s = summary_cache.get(c)
            end = max(c + 0x80, s.end_va) if (s is not None and s.is_chkstk_probe) else (c + 0x80)
            iranges.append((c, end))

    assert dev is not None
    ir = dev.ir
    ir.run_passes(CONCOLIC_PRE_PASSES + pipeline + CONCOLIC_POST_PASSES)
    ok, err = ir.verify()
    if not ok:
        raise RuntimeError(f"Concolic LLVM IR verification failed at {va:#x}: {err}")
    if only_sound and used_default_ind:
        raise RuntimeError(f"x86-32 indirect call with unproven ABI at {va:#x} (--only-sound)")

    fn = proj.add_function(va, name=f"unmut_{va:x}")
    fn.replace_ir(ir)
    return fn, ir, ("concolic/analysis" if used_default_ind else "concolic")


def unmutate_function(
    proj: karyo.Project,
    va: int,
    *,
    pipeline: list[passes.PassSpec],
    raw_state_abi: bool = False,
    resolve_indirect: bool = False,
    use_concolic: bool = False,
    only_sound: bool = False,
    abi: karyo.FuncAbi | None = None,
    prot_secs: list[tuple[int, int]] | None = None,
    iat_effects: dict[int, karyo.CallEffect] | None = None,
    summary_cache: dict[int, karyo.FunctionSummary] | None = None,
) -> tuple[karyo.Function, karyo.LiftedIR, int, str]:
    """Explore CFG, lift to LLVM IR, and run deobfuscation passes on one mutated function."""
    fn = proj.add_function(va, name=f"unmut_{va:x}")
    cfg = fn.cfg()
    cfg_blocks = len(cfg.blocks)
    p_secs = prot_secs if prot_secs is not None else _secondary_exec_sections(proj)
    iat_fx = iat_effects if iat_effects is not None else {}
    s_cache = summary_cache if summary_cache is not None else {}

    if use_concolic:
        fn, ir, mode = _unmutate_concolic(
            proj, va, pipeline=pipeline, abi=abi, only_sound=only_sound,
            prot_secs=p_secs, iat_effects=iat_fx, summary_cache=s_cache,
        )
        return fn, ir, cfg_blocks, mode

    if resolve_indirect or cfg.unresolved_indirect_blocks:
        ir = fn.resolve_indirect_jumps(opt_pipeline=pipeline).ir
        fn.replace_ir(ir)
    else:
        ir = fn.lift(opt_pipeline=pipeline, raw_state_abi=raw_state_abi, abi=abi)

    ok, err = ir.verify()
    if not ok:
        raise RuntimeError(f"LLVM IR verification failed at {va:#x}: {err}")

    ir_txt = ir.text
    if not raw_state_abi and p_secs and (
        "@karyo.intrinsic.clobber_reg" in ir_txt or "@karyo.intrinsic.unexplored" in ir_txt
    ):
        try:
            c_fn, c_ir, c_mode = _unmutate_concolic(
                proj, va, pipeline=pipeline, abi=abi, only_sound=only_sound,
                prot_secs=p_secs, iat_effects=iat_fx, summary_cache=s_cache,
            )
            return c_fn, c_ir, cfg_blocks, c_mode
        except RuntimeError as exc:
            if only_sound and "--only-sound" in str(exc):
                raise
        except Exception:
            pass

    return fn, ir, cfg_blocks, "static"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generic x86 / x86-64 code mutation remover using Karyo.")
    parser.add_argument("--binary", required=True, type=Path, help="Path to unpacked PE binary")
    parser.add_argument("--func", type=lambda x: int(x, 0), nargs="+", default=None, help="Target function VA(s)")
    parser.add_argument("--auto", type=int, nargs="?", const=10, default=None, help="Auto-discover up to N functions (0=all)")
    parser.add_argument("--out", type=Path, default=None, help="Output path for patched PE binary")
    parser.add_argument("--dump-ir", type=Path, default=None, help="Directory to dump cleaned .ll IR files")
    parser.add_argument("--workspace", type=Path, default=None, help="Karyo workspace directory")
    parser.add_argument("--raw-state", action="store_true", help="Lift with raw GPR state ABI + Zydis shim")
    parser.add_argument("--abi", choices=("cdecl", "stdcall", "fastcall", "thiscall"), default=None)
    parser.add_argument("--num-args", type=int, default=4, help="GPR arg count with --abi (default: 4)")
    parser.add_argument("--smt", action="store_true", help="Use DEOBF_SMT_PIPELINE")
    parser.add_argument("--resolve-indirect", action="store_true", help="Run indirect-jump CFG recovery before lifting")
    parser.add_argument("--concolic", action="store_true", help="Use concolic exploration")
    parser.add_argument("--only-sound", action="store_true", help="Fail closed on unproven x86-32 indirect-call ABIs")
    args = parser.parse_args()
    if not args.func and args.auto is None:
        parser.error("Specify --func <va> [...] or --auto [N].")

    binary_path = args.binary.expanduser().resolve()
    if not binary_path.exists():
        sys.exit(f"Error: binary not found: {binary_path}")

    ws_path = args.workspace.expanduser().resolve() if args.workspace else Path(f"/tmp/karyo_unmutate_{binary_path.stem}.karyo")
    if ws_path.exists():
        shutil.rmtree(ws_path)

    t0 = time.perf_counter()
    print(f"[*] Opening {binary_path.name} (workspace: {ws_path})")
    proj = karyo.create(binary_path, ws_path, discover_functions=False)
    print(f"    arch={proj.arch}, image_base={proj.image_base:#x}, imports={len(proj.imports)}")

    target_vas = list(args.func) if args.func else find_mutated_functions(proj, args.auto if args.auto is not None else 10)
    if not target_vas:
        sys.exit("Error: no mutated function candidates found.")
    print(f"[*] Processing {len(target_vas)} target function(s)...")

    pipeline = list(passes.DEOBF_SMT_PIPELINE if args.smt else passes.DEOBF_STANDARD_PIPELINE) + [
        passes.StripDeadTiming, passes.PassSpec("default<Oz>"),
        passes.FlagCompareFold, passes.BranchCondProp, passes.FiniteSetProp,
        passes.PassSpec("bdce"), passes.InstCombine, passes.SimplifyCFG, passes.ADCE,
    ]
    explicit_abi = (
        karyo.FuncAbi(calling_conv=args.abi, params=["gpr"] * args.num_args, ret="gpr")
        if args.abi and not args.raw_state else None
    )
    prot_secs = _secondary_exec_sections(proj)
    iat_effects = proj.iat_callee_effects() if hasattr(proj, "iat_callee_effects") else {}
    summary_cache: dict[int, karyo.FunctionSummary] = {}

    cleaned: list[tuple[int, karyo.Function, karyo.LiftedIR]] = []
    with proj.experiment("unmutate") as exp:
        for va in target_vas:
            t_fn = time.perf_counter()
            try:
                fn, ir, cfg_blks, mode = unmutate_function(
                    proj, va, pipeline=pipeline, raw_state_abi=args.raw_state,
                    resolve_indirect=args.resolve_indirect, use_concolic=args.concolic,
                    only_sound=args.only_sound, abi=explicit_abi,
                    prot_secs=prot_secs, iat_effects=iat_effects, summary_cache=summary_cache,
                )
            except Exception as exc:
                print(f"  [!] {va:#x}: skipped ({exc})")
                continue
            if args.out is not None:
                try:
                    ir.emit_coff()
                except Exception as exc:
                    print(f"  [!] {va:#x} [{mode}]: lifted ({ir.metrics.block_count} blks) but not COFF-ready ({str(exc).splitlines()[0]})")
                    continue
            dt_ms = (time.perf_counter() - t_fn) * 1000.0
            print(f"  [+] {va:#x} [{mode}]: cfg={cfg_blks:3d} blks -> ir={ir.metrics.block_count:3d} blks, {ir.metrics.insn_count:4d} insns ({dt_ms:.1f}ms)")
            cleaned.append((va, fn, ir))
        if not cleaned:
            sys.exit("Error: no functions were cleanly unmutated.")
        exp.commit(f"Unmutated {len(cleaned)} function(s)")

    if args.dump_ir:
        args.dump_ir.mkdir(parents=True, exist_ok=True)
        for va, _, ir in cleaned:
            (args.dump_ir / f"unmut_{va:x}.ll").write_text(ir.text)
        print(f"[*] Wrote {len(cleaned)} LLVM IR file(s) to {args.dump_ir}")

    if args.out:
        out_path = args.out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rep = proj.patch_binary(out_path, functions=[fn for _, fn, _ in cleaned], use_raw_state_shim=args.raw_state).to_dict()
        print(f"[+] Patched {len(cleaned)} function(s) to {out_path} (.karyo @ {rep['karyo_section_va']}, {rep['karyo_section_size']} bytes):")
        for info in rep["functions"]:
            print(f"    {info['original_va']} -> body={info['injected_code_va']} (detour={info['detour_target_va']}, size={info['code_size']}B, relocs={info['relocations_applied']})")

    print(f"[*] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
