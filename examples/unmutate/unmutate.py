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


def find_mutated_functions(proj: karyo.Project, limit: int) -> list[int]:
    """Heuristically locate mutated native function entries in executable sections."""
    prot_secs = _protected_sections(proj)
    target_secs = prot_secs or [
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
        # x86-32: first look for `.text` function entries redirected via `jmp rel32` into
        # secondary executable sections (common when mutated bodies are relocated out of `.text`).
        text_sec = next((s for s in proj.sections if s["name"].lower() == ".text"), None)
        if text_sec is not None and prot_secs:
            t_lo = text_sec["va"]
            t_hi = t_lo + max(text_sec["virtual_size"], text_sec["raw_size"])
            tdata = proj.overlay.read(t_lo, t_hi - t_lo) or b""
            call_targets: set[int] = set()
            idx = 0
            while True:
                idx = tdata.find(b"\xe8", idx)
                if idx < 0 or idx + 5 > len(tdata):
                    break
                rel = struct.unpack_from("<i", tdata, idx + 1)[0]
                tgt = (t_lo + idx + 5 + rel) & 0xFFFFFFFF
                if t_lo <= tgt < t_hi:
                    call_targets.add(tgt)
                idx += 1
            rdata_ptrs: set[int] = set()
            for s in proj.sections:
                if s["name"].lower() == ".rdata":
                    r_lo = s["va"]
                    r_sz = max(s["virtual_size"], s["raw_size"])
                    rdata = proj.overlay.read(r_lo, r_sz) or b""
                    for off in range(0, len(rdata) - 3, 4):
                        v = struct.unpack_from("<I", rdata, off)[0]
                        if t_lo <= v < t_hi:
                            rdata_ptrs.add(v)
            idx = 0
            while True:
                idx = tdata.find(b"\xe9", idx)
                if idx < 0 or idx + 5 > len(tdata):
                    break
                rel = struct.unpack_from("<i", tdata, idx + 1)[0]
                va = t_lo + idx
                tgt = (va + 5 + rel) & 0xFFFFFFFF
                if any(lo <= tgt < hi for lo, hi in prot_secs):
                    prev = tdata[idx - 1] if idx > 0 else 0xCC
                    is_ret_n = idx >= 3 and tdata[idx - 3] == 0xC2 and tdata[idx - 1] == 0x00
                    is_entry = (
                        va in call_targets
                        or va in rdata_ptrs
                        or ((va & 0xF) == 0 and (prev in (0xCC, 0x90, 0xC3) or is_ret_n))
                    )
                    if is_entry:
                        insns = proj.disasm(tgt, max_insns=6)
                        is_vm_stub = (
                            len(insns) >= 2
                            and insns[0]["mnemonic"] == "push"
                            and insns[1]["mnemonic"] == "call"
                            and insns[0]["text"].startswith("push 0x")
                        )
                        if not is_vm_stub:
                            candidates.append(va)
                idx += 1

        # Also scan executable sections for inline mutated `push ebp; <junk>; mov ebp, esp` prologues.
        if not candidates:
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
        ops = txt[len(mnem):].strip().split(",")
        dst = ops[0].strip() if ops else ""
        src = ",".join(ops[1:]).strip() if len(ops) > 1 else ""
        if mnem == "xor" and dst == src and dst in ("ecx", "cx", "cl", "ch"):
            return False
        if "ecx" in src or "[ecx" in dst or "+ecx" in dst:
            return True
        if mnem in ("mov", "lea", "pop", "movzx", "movsx") and dst == "ecx":
            return False
        if dst in ("ecx", "cx", "cl", "ch") and mnem not in ("xor",):
            return True
        if mnem in ("call", "jmp", "ret"):
            break
    return False


def _unmutate_concolic(
    proj: karyo.Project,
    va: int,
    *,
    pipeline: list[passes.PassSpec],
    abi: karyo.FuncAbi | None = None,
    only_sound: bool = False,
    prot_secs: list[tuple[int, int]],
    iat_effects: dict[int, karyo.CallEffect],
    pop_cache: dict[int, karyo.CallEffect | None],
) -> tuple[karyo.Function, karyo.LiftedIR, str]:
    """Explore and lift a mutated function concolically, inlining outlined gadgets and code caves."""
    def in_prot(addr: int) -> bool:
        return any(lo <= addr < hi for lo, hi in prot_secs)

    def is_mutated_cave(addr: int) -> bool:
        if in_prot(addr):
            return True
        for ins in proj.disasm(addr, max_insns=20):
            mn = ins["mnemonic"]
            if mn in ("ret", "int3", "ud2", "hlt"):
                break
            if mn.startswith("j") and "0x" in ins["text"]:
                try:
                    if in_prot(int(ins["text"].split()[1], 16)):
                        return True
                except ValueError:
                    pass
        return False

    def _caller_cleanup_bytes(ret_va: int) -> int | None:
        """Return K if code at `ret_va` performs cdecl caller cleanup (`add esp, K` or `pop ecx`)."""
        cur = ret_va
        for _ in range(2):
            insns = proj.disasm(cur, max_insns=8)
            if not insns:
                return None
            if insns[0]["mnemonic"] == "jmp" and "0x" in insns[0]["text"]:
                try:
                    cur = int(insns[0]["text"].split()[1], 16)
                    continue
                except ValueError:
                    return None
            for i, ins in enumerate(insns):
                mn = ins["mnemonic"]
                txt = ins["text"]
                if mn == "add" and txt.startswith("add esp, 0x"):
                    # Avoid mistaking function epilogue `add esp, N; pop ebp; ret` for cdecl cleanup.
                    nxt = insns[i + 1 : i + 3]
                    if any(n["mnemonic"] == "ret" or n["text"] == "pop ebp" for n in nxt):
                        return None
                    try:
                        k = int(txt.split(",")[1].strip(), 16)
                        if 0 < k <= 0x40 and (k % 4) == 0:
                            return k
                    except ValueError:
                        pass
                    return None
                if mn == "pop" and txt == "pop ecx":
                    nxt = insns[i + 1 : i + 2]
                    if nxt and nxt[0]["mnemonic"] == "ret":
                        return None
                    return 4
                if mn in ("call", "ret", "jmp") or mn.startswith("j"):
                    return None
            return None
        return None

    stack_base = 0x50000000 if proj.arch == "x86" else 0x5000000F0000
    stack_top = stack_base + 0x10000
    sentinel_va = stack_top + 0xFFF

    def _follow_jmp_target(addr: int) -> int | None:
        insns = proj.disasm(addr, max_insns=1)
        if insns and insns[0]["mnemonic"] == "jmp" and "0x" in insns[0]["text"]:
            try:
                return int(insns[0]["text"].split()[1], 16)
            except ValueError:
                return None
        return None

    def _parse_ret_pop(ins: dict) -> int | None:
        if ins["mnemonic"] != "ret":
            return None
        parts = ins["text"].split()
        if len(parts) == 1:
            return 0
        if len(parts) == 2 and parts[1].startswith("0x"):
            return int(parts[1], 16)
        return None

    def _collect_ret_pops(entry_va: int) -> tuple[set[int], list[dict]]:
        """Collect `ret N` stack-pop sizes across a callee, following ILT/tail-jmp thunks."""
        cur = entry_va
        for _ in range(2):
            nxt = _follow_jmp_target(cur)
            if nxt is None or nxt == cur:
                break
            cur = nxt
        first = proj.disasm(cur, max_insns=10)
        callee = proj.add_function(cur, name=f"callee_{cur:x}")
        ccfg = callee.cfg()
        pops: set[int] = set()
        tail_targets: set[int] = set()
        blks = list(ccfg.blocks.values()) if isinstance(ccfg.blocks, dict) else list(ccfg.blocks)
        blk_starts = {b.start_va for b in blks}
        for b in blks:
            last_ins = None
            for ins in proj.disasm(b.start_va, max_insns=200):
                if ins["va"] >= b.end_va:
                    break
                last_ins = ins
                rp = _parse_ret_pop(ins)
                if rp is not None:
                    pops.add(rp)
            if last_ins and last_ins["mnemonic"] == "jmp" and "0x" in last_ins["text"]:
                try:
                    t = int(last_ins["text"].split()[1], 16)
                    if t != cur and t not in blk_starts:
                        tail_targets.add(t)
                except ValueError:
                    pass
        if not pops and len(tail_targets) == 1:
            t = next(iter(tail_targets))
            for ins in proj.disasm(t, max_insns=40):
                if ins["mnemonic"] in ("int3", "ud2", "hlt", "jmp"):
                    break
                rp = _parse_ret_pop(ins)
                if rp is not None:
                    pops.add(rp)
                    break
        return pops, first

    def _chkstk_end_va(start_va: int) -> int:
        end_va = start_va + 0x20
        for ins in proj.disasm(start_va, max_insns=30):
            if ins["mnemonic"] in ("int3", "ud2", "hlt"):
                return ins["va"]
            end_va = ins["va"] + 8
        return min(end_va, start_va + 0x38)

    def make_call_hook(
        cur_iranges: list[tuple[int, int]],
        discovered_caves: set[int],
        discovered_chkstk: set[int],
        used_fallback_ind: list[bool],
        allow_ebp_fsp: bool,
    ):
        frame_sp: list[int | None] = [None]

        def _fallback_ind_effect():
            used_fallback_ind[0] = True
            if only_sound:
                return None
            return karyo.CallEffect(
                symbol_name="",
                arity=-1,
                stdcall_pop_bytes=0,
                calling_conv="cdecl",
                volatile_clobber_policy="zero",
            )

        def on_call(state, target_va: int):
            if target_va == 0:
                # Promoted indirect call / virtual call on x86-32: infer ABI conservatively.
                if proj.arch != "x86":
                    return None
                esp = state.reg("esp")
                if esp is None or not (stack_base <= esp <= stack_top):
                    return _fallback_ind_effect()
                ret_va = state.mem(esp, 4)
                if ret_va is None:
                    return None
                if ret_va == sentinel_va:
                    # Keep `jmp`-based leaf switch tables open; in analysis mode allow `ret`-based
                    # tail virtual calls (`push [vtable+off]; ret [N]`) to lower as tail calls.
                    if not only_sound:
                        term_ins = proj.disasm(state.pc, max_insns=1)
                        if term_ins and term_ins[0]["mnemonic"] == "ret":
                            return _fallback_ind_effect()
                    return None
                cdecl_k = _caller_cleanup_bytes(ret_va)
                if cdecl_k is not None:
                    return karyo.CallEffect(
                        symbol_name="",
                        arity=cdecl_k // 4,
                        stdcall_pop_bytes=0,
                        calling_conv="cdecl",
                        volatile_clobber_policy="zero",
                    )
                fsp = frame_sp[0]
                if fsp is None and allow_ebp_fsp and not only_sound:
                    ebp = state.reg("ebp")
                    if ebp is not None and stack_base <= ebp <= stack_top:
                        fsp = ebp
                if fsp is None:
                    return _fallback_ind_effect()
                pop = fsp - (esp + 4)
                if not (0 <= pop <= 0x20 and (pop % 4) == 0):
                    return _fallback_ind_effect()
                if frame_sp[0] is None:
                    used_fallback_ind[0] = True
                return karyo.CallEffect(
                    symbol_name="",
                    arity=1 + (pop // 4),
                    stdcall_pop_bytes=pop,
                    calling_conv="thiscall",
                    volatile_clobber_policy="zero",
                )

            # Never hijack internal code ranges (protected sections, discovered caves, inlined __chkstk).
            if any(lo <= target_va < hi for lo, hi in cur_iranges):
                return None
            # Reuse cached ABI for already-unmutated target callees before checking cave patterns.
            if target_va != va and target_va in pop_cache and pop_cache[target_va] is not None:
                eff = pop_cache[target_va]
                if eff.calling_conv in ("thiscall", "stdcall"):
                    esp = state.reg("esp")
                    if esp is not None:
                        post_sp = esp + 4 + eff.stdcall_pop_bytes
                        if stack_base <= post_sp <= stack_top:
                            if frame_sp[0] is None or post_sp < frame_sp[0]:
                                frame_sp[0] = post_sp
                return eff
            if is_mutated_cave(target_va):
                discovered_caves.add(target_va)
                return None
            if proj.arch != "x86":
                return None
            first = proj.disasm(target_va, max_insns=10)
            # Inline MSVC x86-32 __chkstk / _alloca_probe (adjusts esp -= eax, preserves ecx).
            if (
                len(first) >= 3
                and first[0]["text"] == "push ecx"
                and first[1]["text"] == "lea ecx, [esp+0x04]"
                and first[2]["text"] == "sub ecx, eax"
            ):
                discovered_chkstk.add(target_va)
                return None
            if target_va in pop_cache:
                eff = pop_cache[target_va]
            else:
                eff = None
                try:
                    pops, real_first = _collect_ret_pops(target_va)
                    if len(pops) == 1:
                        n = next(iter(pops))
                        is_this = _reads_ecx_before_write(real_first)
                        cc = "thiscall" if is_this else ("stdcall" if n > 0 else "cdecl")
                        arity = -1 if cc == "cdecl" else ((n // 4) + (1 if is_this else 0))
                        eff = karyo.CallEffect(
                            symbol_name=f"__karyo_va_{target_va:x}",
                            arity=arity,
                            stdcall_pop_bytes=n,
                            calling_conv=cc,
                            volatile_clobber_policy="zero",
                        )
                except Exception:
                    eff = None
                pop_cache[target_va] = eff

            # Track resting frame SP from resolved callee-cleanup calls (strictly inside stack).
            if eff is not None and eff.calling_conv in ("thiscall", "stdcall"):
                esp = state.reg("esp")
                if esp is not None:
                    post_sp = esp + 4 + eff.stdcall_pop_bytes
                    if stack_base <= post_sp <= stack_top:
                        if frame_sp[0] is None or post_sp < frame_sp[0]:
                            frame_sp[0] = post_sp
            return eff
        return on_call

    extra_caves: set[int] = set()
    extra_chkstk: set[int] = set()
    iranges: list[tuple[int, int]] = list(prot_secs)
    if not in_prot(va):
        iranges.append((va, va + 0x20))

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

    def _live_intrinsic_count(ir_text: str, name: str) -> int:
        needle = f"@{name}("
        return sum(1 for line in ir_text.splitlines() if "call " in line and needle in line)

    def _run_explore(
        max_nodes: int,
        max_revisits: int,
        max_splits: int,
        *,
        use_smt: bool = False,
        allow_ebp_fsp: bool = False,
    ):
        nonlocal extra_caves, extra_chkstk
        dev_res = None
        fallback_ind = [False]
        for _ in range(5):
            discovered: set[int] = set()
            disc_chkstk: set[int] = set()
            fallback_ind = [False]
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
                ),
                call_boundary=karyo.CallBoundarySpec(
                    internal_ranges=iranges,
                    callee_effects=dict(iat_effects),
                    auto_inline_max_insns=64,
                    auto_noop_security_cookie=True,
                    speculative_indirect_tail_calls=True,
                    volatile_clobber_policy="zero",
                    custom_call_fn=make_call_hook(iranges, discovered, disc_chkstk, fallback_ind, allow_ebp_fsp),
                ),
                budgets=karyo.ConcolicBudgetSpec(
                    max_nodes=max_nodes, max_node_revisits=max_revisits, max_node_splits=max_splits
                ),
                indirect=karyo.ConcolicIndirectSpec(
                    finite_domain=True, max_rounds=12 if use_smt else 8, use_smt=use_smt
                ),
                post_opt=karyo.ConcolicPostOptSpec(level="full"),
            )
            dev_res = proj.explore_concolic(cfg)
            new_caves = discovered - extra_caves
            new_chkstk = disc_chkstk - extra_chkstk
            if not new_caves and not new_chkstk:
                break
            extra_caves |= new_caves
            extra_chkstk |= new_chkstk
            for c in sorted(new_caves):
                iranges.append((c, c + 0x80))
            for c in sorted(new_chkstk):
                iranges.append((c, _chkstk_end_va(c)))
        assert dev_res is not None
        lifted = dev_res.ir
        lifted.run_passes(concolic_cleanup)
        return dev_res, lifted, fallback_ind[0]

    dev_res, ir, has_fallback_ind = _run_explore(4000, 8, 32)
    ir_txt = ir.text
    ji_cnt = _live_intrinsic_count(ir_txt, "karyo.jump_indirect")
    if ji_cnt > 0 and has_fallback_ind and not only_sound:
        dev2, ir2, fb2 = _run_explore(4000, 8, 32, allow_ebp_fsp=True)
        ir2_txt = ir2.text
        if _live_intrinsic_count(ir2_txt, "karyo.jump_indirect") < ji_cnt:
            dev_res, ir, has_fallback_ind, ir_txt = dev2, ir2, fb2, ir2_txt
            ji_cnt = _live_intrinsic_count(ir_txt, "karyo.jump_indirect")
    has_open_jmp_switch = any(
        getattr(s, "xfer_kind", "") == "jmp" for s in getattr(dev_res, "jump_indirect_sites", ())
    )
    if ji_cnt > 0 and has_open_jmp_switch:
        dev3, ir3, fb3 = _run_explore(4000, 8, 32, use_smt=True, allow_ebp_fsp=(has_fallback_ind and not only_sound))
        ir3_txt = ir3.text
        if _live_intrinsic_count(ir3_txt, "karyo.jump_indirect") < ji_cnt:
            dev_res, ir, has_fallback_ind, ir_txt = dev3, ir3, fb3, ir3_txt
            ji_cnt = _live_intrinsic_count(ir_txt, "karyo.jump_indirect")
    if _live_intrinsic_count(ir_txt, "karyo.intrinsic.unexplored") > 0:
        dev4, ir4, fb4 = _run_explore(
            12000, 24, 64, use_smt=(ji_cnt > 0 and has_open_jmp_switch), allow_ebp_fsp=(has_fallback_ind and not only_sound)
        )
        dev_res, ir, has_fallback_ind, ir_txt = dev4, ir4, fb4, ir4.text

    # Cache recovered x86-32 return stack-pop (`stack_top_delta`) so callers in a batch run
    # get exact ABI specs if they call this mutated function directly.
    if proj.arch == "x86" and ji_cnt == 0 and dev_res.vm_exits > 0:
        deltas = {
            rs.stack_top_delta
            for rs in getattr(dev_res, "ret_sites", ())
            if getattr(rs, "stack_top_delta", None) is not None and rs.stack_top_delta >= 0 and (rs.stack_top_delta % 4) == 0
        }
        if len(deltas) == 1:
            n = next(iter(deltas))
            is_this = "%ecx" in ir_txt.splitlines()[0] if ir_txt else False
            for line in ir_txt.splitlines():
                if line.startswith("define "):
                    is_this = "inreg %ecx" in line and "%ecx" in ir_txt.split("{", 1)[-1]
                    break
            cc = "thiscall" if is_this else ("stdcall" if n > 0 else "cdecl")
            arity = -1 if cc == "cdecl" else ((n // 4) + (1 if is_this else 0))
            pop_cache[va] = karyo.CallEffect(
                symbol_name=f"__karyo_va_{va:x}",
                arity=arity,
                stdcall_pop_bytes=n,
                calling_conv=cc,
                volatile_clobber_policy="zero",
            )

    ok, err = ir.verify()
    if not ok:
        raise RuntimeError(f"Concolic LLVM IR verification failed at {va:#x}: {err}")
    has_default_ind_call = proj.arch == "x86" and has_fallback_ind and any(
        "call " in line and " %" in line and "(" in line and "x86_thiscallcc" not in line and "x86_stdcallcc" not in line
        for line in ir_txt.splitlines()
    )
    if only_sound and has_default_ind_call:
        raise RuntimeError(
            f"x86-32 indirect call with unknown calling convention/stack-pop at {va:#x} (--only-sound)"
        )
    fn = proj.add_function(va, name=f"unmut_{va:x}")
    fn.replace_ir(ir)
    mode_tag = "concolic/analysis" if has_default_ind_call else "concolic"
    return fn, ir, mode_tag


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
        fn, ir, mode_tag = _unmutate_concolic(
            proj, va, pipeline=pipeline, abi=abi, only_sound=only_sound,
            prot_secs=p_secs, iat_effects=iat_fx, pop_cache=p_cache,
        )
        return fn, ir, cfg_blocks, mode_tag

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
            c_fn, c_ir, c_mode = _unmutate_concolic(
                proj, va, pipeline=pipeline, abi=abi, only_sound=only_sound,
                prot_secs=p_secs, iat_effects=iat_fx, pop_cache=p_cache,
            )
            return c_fn, c_ir, cfg_blocks, c_mode
        except RuntimeError as exc:
            if only_sound and "--only-sound" in str(exc):
                raise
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
    parser.add_argument(
        "--only-sound",
        action="store_true",
        help="Strict fail-closed mode: refuse to patch x86-32 functions with unproven indirect-call ABIs (default optimizes for IDA/Hex-Rays static analysis coverage)",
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

    target_vas = list(args.func) if args.func else find_mutated_functions(proj, args.auto if args.auto is not None else 10)
    if not target_vas:
        print("Error: no mutated function candidates found.", file=sys.stderr)
        sys.exit(1)
    print(f"[*] Processing {len(target_vas)} target function(s)...")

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
                    only_sound=args.only_sound,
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
