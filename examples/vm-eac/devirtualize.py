#!/usr/bin/env python3
"""EasyAntiCheat (EAC) x64 DriverEntry devirtualizer built on Karyo's structured IR & site-scoped APIs.

Architecture:
  1. Discovers `.text` and EAC's executable VM section(s) from the PE32+ image.
  2. Configures `ConcolicConfig` for EAC's `r12`-anchored VM context:
       - `vpc_expr = [r12 + 0x190]`
       - `custom_key_fn` hashing `[r12 + 0x198]` and `[r12 + 0x199]` unconditionally
       - `dispatcher_stack_window = 16`
       - `CallBoundarySpec.custom_call_fn` separating real `.text` subfunctions (`.pdata`
         entries or `jmp <vm_section>` thunks) from inline VM handler continuations.
  3. Runs a site-scoped iterative resolution loop (`resume_from` + `resume_ir` + `site_targets`):
       - Unpacks SLP vectors (`scalarizer`) and folds EAC's SplitMix64 hash-collision opaque
         predicates via Karyo's structured SSA graph (`ir.blocks`, `ir.sccs("ssa")`, `ir.fold_icmp`).
       - Prunes covered `switch` defaults via native `ir.prune_covered_switches()`.
       - Evaluates remaining `@karyo.jump_indirect(..., site_id)` sites per `site_id` using
         Karyo's native `ir.eval_boolean_cone(..., strict_01=True)` and injects valid EAC stub
         targets via `site_targets={site_id: [...]}` (zero `force_succ` cross-site pollution).
       - Prints `res.ret_sites` stack/return telemetry on every round.
  4. Runs final LLVM + MBA cleanup, verifies IR, and optionally emits `.ll`, COFF `.obj`,
     or a patched `.sys` binary.
"""
from __future__ import annotations

import argparse
import dataclasses
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "build" / "python", REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import karyo

MASK64 = (1 << 64) - 1


def align(v: int, a: int = 0x1000) -> int:
    return (v + a - 1) & ~(a - 1)


def find_driver_entry_va(proj: karyo.Project) -> int:
    """Locate DriverEntry called from GsDriverEntry (the PE EntryPoint)."""
    calls = [
        insn["direct_target"]
        for insn in proj.disasm(proj.entry_point, max_insns=20)
        if insn["is_call"] and insn["direct_target"] is not None
    ]
    return calls[-1] if calls else proj.entry_point


def find_exec_sections(
    proj: karyo.Project,
) -> tuple[tuple[int, int], tuple[int, int], list[tuple[int, int]]]:
    """Return (.text range, primary VM section range, all executable ranges)."""
    text_range: tuple[int, int] | None = None
    vm_candidates: list[tuple[int, int]] = []
    all_exec: list[tuple[int, int]] = []
    for sec in proj.sections:
        if "x" not in sec["perm"]:
            continue
        lo = sec["va"]
        hi = lo + align(max(sec["virtual_size"], sec["raw_size"]))
        all_exec.append((lo, hi))
        if sec["name"] == ".text":
            text_range = (lo, hi)
        else:
            vm_candidates.append((lo, hi))
    if text_range is None:
        raise RuntimeError("Could not find executable .text section")
    vm_range = max(vm_candidates, key=lambda r: r[1] - r[0]) if vm_candidates else text_range
    return text_range, vm_range, all_exec


def classify_eac_stub(proj: karyo.Project, va: int) -> tuple[bool, bool]:
    """Follow up to 8 direct `jmp` hops and return (is_valid_eac_stub, is_vmexit_ret_stub)."""
    cur = va
    for _ in range(8):
        insns = proj.disasm(cur, max_insns=6)
        if not insns:
            return False, False
        if insns[0]["mnemonic"] == "jmp" and insns[0]["direct_target"] is not None:
            cur = insns[0]["direct_target"]
            continue
        txts = [i["text"] for i in insns]
        if len(txts) >= 4 and txts[0] == "mov rsp, r12" and txts[3] == "ret":
            return True, True
        if txts[0].startswith(("mov rsp, r12", "lea rsp, [rsp-0x1C0]", "mov rax, 0x")) or (
            txts[0].startswith("mov ") and "[r12" in txts[0]
        ):
            return True, False
        if len(txts) >= 2 and txts[0] == "push rbp" and txts[1] == "mov rbp, rsp":
            return True, False
        if len(txts) >= 3 and txts[0] == "and rsp, 0xFFFFFFFFFFFFFFF0" and txts[1] == "sub rsp, 0x08":
            return True, False
        return False, False
    return False, False


def _is_large_odd_const(op: karyo.IRValue) -> bool:
    if not op.is_const or op.const_int is None:
        return False
    u = op.const_int & MASK64
    return (u & 1) == 1 and u > 0x100000000 and ((MASK64 - u) > 0x100000000)


def _is_hash_cmp_const(op: karyo.IRValue, image_base: int, vm_hi: int) -> bool:
    """True if `op` is a 64-bit SplitMix64 hash-comparison constant (not a small int or image VA)."""
    if not op.is_const or op.const_int is None:
        return False
    u = op.const_int & MASK64
    if u < 0x10000000 or u > (MASK64 - 0x10000000):
        return False
    if image_base <= u < vm_hi:
        return False
    return True


def fold_eac_splitmix_predicates(
    ir: karyo.LiftedIR,
    image_base: int,
    vm_hi: int,
    *,
    allow_phi_taint: bool = False,
) -> int:
    """Fold EAC's SplitMix64 hash-collision opaque `icmp eq/ne` predicates via structured IR verbs.

    Uses `ir.sccs("ssa")` to protect loop-variant SCC cycles from ever being folded into
    infinite loops, and folds each qualifying `icmp` directly with `ir.fold_icmp(...)`.
    """
    blocks = ir.blocks
    by_pos: dict[tuple[int, int], karyo.IRInstruction] = {}
    for bb in blocks:
        for ins in bb.insts:
            by_pos[(ins.bb_index, ins.inst_index)] = ins

    # Compute SSA nodes in non-trivial cycles (loop-variant PHIs and their cyclic cones)
    cyclic_ssa: set[str] = set()
    for comp in ir.sccs("ssa"):
        if len(comp) > 1:
            cyclic_ssa.update(comp)
    for ins in by_pos.values():
        if ins.opcode == "phi" and ins.name and any(op.name == ins.name for op in ins.operands):
            cyclic_ssa.add(ins.name)

    def get_def(val: karyo.IRValue) -> karyo.IRInstruction | None:
        if val.def_bb_index is None or val.def_inst_index is None:
            return None
        return by_pos.get((val.def_bb_index, val.def_inst_index))

    # 1. O(V + E) SplitMix64 shift & hash-node detection
    memo_lshr32: dict[tuple[int, int], bool] = {}

    def has_splitmix_shift(ins: karyo.IRInstruction) -> bool:
        key = (ins.bb_index, ins.inst_index)
        if key in memo_lshr32:
            return memo_lshr32[key]
        memo_lshr32[key] = False
        res = False
        if ins.opcode == "lshr":
            if len(ins.operands) >= 2 and ins.operands[1].is_const and ins.operands[1].const_int in (32, 60):
                res = True
            elif len(ins.operands) >= 2:
                d0, d1 = get_def(ins.operands[0]), get_def(ins.operands[1])
                if (d0 is not None and has_splitmix_shift(d0)) or (d1 is not None and has_splitmix_shift(d1)):
                    res = True
        elif ins.opcode in ("xor", "mul", "add", "sub", "shufflevector", "extractelement", "insertelement"):
            for op in ins.operands:
                d = get_def(op)
                if d is not None and has_splitmix_shift(d):
                    res = True
                    break
        memo_lshr32[key] = res
        return res

    memo_sm: dict[tuple[int, int], bool] = {}

    def is_splitmix_node(ins: karyo.IRInstruction) -> bool:
        key = (ins.bb_index, ins.inst_index)
        if key in memo_sm:
            return memo_sm[key]
        memo_sm[key] = False
        res = False
        if ins.opcode == "mul" and ins.bitwidth == 64:
            if any(_is_large_odd_const(op) for op in ins.operands):
                for op in ins.operands:
                    d = get_def(op)
                    if d is not None and has_splitmix_shift(d):
                        res = True
                        break
        elif ins.opcode in ("xor", "add", "sub", "select", "freeze", "extractelement", "shufflevector"):
            for op in ins.operands:
                d = get_def(op)
                if d is not None and is_splitmix_node(d):
                    res = True
                    break
        elif ins.opcode == "phi" and allow_phi_taint and ins.name not in cyclic_ssa:
            for op in ins.operands:
                d = get_def(op)
                if d is not None and is_splitmix_node(d):
                    res = True
                    break
        memo_sm[key] = res
        return res

    # 2. O(V + E) runtime-tainted SSA cone detection (excluding cyclic SCCs)
    memo_taint: dict[tuple[int, int], bool] = {}

    def is_runtime_tainted(ins: karyo.IRInstruction) -> bool:
        key = (ins.bb_index, ins.inst_index)
        if key in memo_taint:
            return memo_taint[key]
        memo_taint[key] = False
        if ins.name in cyclic_ssa:
            return False
        res = False
        if ins.opcode in ("load", "call", "ptrtoint", "alloca"):
            res = True
        elif ins.opcode == "phi" and not allow_phi_taint:
            res = False
        else:
            for op in ins.operands:
                if op.is_arg:
                    res = True
                    break
                d = get_def(op)
                if d is not None and is_runtime_tainted(d):
                    res = True
                    break
        memo_taint[key] = res
        return res

    # 3. Collect all qualifying `icmp eq/ne i64 %sm, <hash_const>` outside cyclic SCCs
    to_fold: list[tuple[karyo.IRInstruction, bool]] = []
    for ins in by_pos.values():
        if ins.opcode != "icmp" or ins.name in cyclic_ssa or len(ins.operands) != 2:
            continue
        txt = ins.text
        if "icmp eq i64 " in txt:
            fold_val = False
        elif "icmp ne i64 " in txt:
            fold_val = True
        else:
            continue
        op0, op1 = ins.operands[0], ins.operands[1]
        if _is_hash_cmp_const(op1, image_base, vm_hi):
            lhs = get_def(op0)
        elif _is_hash_cmp_const(op0, image_base, vm_hi):
            lhs = get_def(op1)
        else:
            continue
        if lhs is None or lhs.name in cyclic_ssa:
            continue
        if is_splitmix_node(lhs) and is_runtime_tainted(lhs):
            to_fold.append((ins, fold_val))

    # Fold in descending (bb_index, inst_index) order so erasing an icmp never shifts earlier indices
    folded_total = 0
    for ins, val in sorted(to_fold, key=lambda x: (x[0].bb_index, x[0].inst_index), reverse=True):
        fresh_ins = dataclasses.replace(ins, ir_version=ir._version)
        if ir.fold_icmp(fresh_ins, val):
            folded_total += 1

    return folded_total


def harvest_site_targets(
    proj: karyo.Project,
    res: karyo.ConcolicResult,
    text_lo: int,
    vm_hi: int,
) -> tuple[dict[int, list[int]], list[tuple[int, int, list[int]]]]:
    """Evaluate open `@karyo.jump_indirect(..., site_id)` sites per `site_id` using
    Karyo's native `ir.eval_boolean_cone(..., strict_01=True)`."""
    ir = res.ir
    by_pos: dict[tuple[int, int], karyo.IRInstruction] = {}
    ji_insts: list[karyo.IRInstruction] = []
    for bb in ir.blocks:
        for ins in bb.insts:
            by_pos[(ins.bb_index, ins.inst_index)] = ins
            if ins.is_karyo_indirect_br() and ins.callee == "karyo.jump_indirect":
                ji_insts.append(ins)

    open_site_ids = {s.site_id: s for s in res.jump_indirect_sites}
    site_targets: dict[int, list[int]] = {}
    vmexit_hits: list[tuple[int, int, list[int]]] = []
    image_base = proj.image_base
    max_rva = vm_hi - image_base

    for ins in ji_insts:
        if len(ins.operands) < 3:
            continue
        tgt_op, from_op, sid_op = ins.operands[0], ins.operands[1], ins.operands[2]
        if not sid_op.is_const or sid_op.const_int is None:
            continue
        site_id = int(sid_op.const_int)
        if open_site_ids and site_id not in open_site_ids:
            continue
        from_va = int(from_op.const_int) & MASK64 if (from_op.is_const and from_op.const_int is not None) else 0

        raw_vals: list[int] | None = None
        if tgt_op.is_const and tgt_op.const_int is not None:
            raw_vals = [int(tgt_op.const_int) & MASK64]
        elif tgt_op.def_bb_index is not None and tgt_op.def_inst_index is not None:
            def_ins = by_pos.get((tgt_op.def_bb_index, tgt_op.def_inst_index))
            if def_ins is not None:
                raw_vals = ir.eval_boolean_cone(def_ins, strict_01=True, max_leaves=14)

        if not raw_vals:
            continue

        candidates: set[int] = set()
        for v in raw_vals:
            v64 = v & MASK64
            candidates.add(v64)
            if 0x1000 <= v64 < max_rva:
                candidates.add(image_base + v64)

        valid: list[int] = []
        ret_stubs: list[int] = []
        for va in sorted(candidates):
            if text_lo <= va < vm_hi:
                ok, is_ret = classify_eac_stub(proj, va)
                if ok:
                    valid.append(va)
                    if is_ret:
                        ret_stubs.append(va)

        if valid:
            merged = sorted(set(site_targets.get(site_id, [])) | set(valid))
            site_targets[site_id] = merged
            if ret_stubs:
                vmexit_hits.append((site_id, from_va, ret_stubs))

    return site_targets, vmexit_hits


def main() -> None:
    sys.setrecursionlimit(20000)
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
    parser.add_argument("--resolve-rounds", type=int, default=32, help="Max site-scoped resume rounds (default: 32)")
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

    def call_boundary_fn(_state, target_va: int):
        if is_external_sub(target_va):
            return (f"sub_{target_va:x}", 4)
        return None

    def custom_key_fn(state, _next_addr: int, h: int) -> int:
        r12 = state.reg("r12")
        if r12 is not None:
            for off in (0x198, 0x199):
                val = state.mem(r12 + off, 8)
                if val is not None:
                    h = ((h ^ val) * 1099511628211) & MASK64
        return h

    cfg = karyo.ConcolicConfig(
        entry_va=entry_va,
        func_name="DriverEntry" if args.func is None else f"sub_{entry_va:x}",
        num_args=args.num_args,
        initial_reg_policy="zero",
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.reg_mem("r12", 0x190, 8),
            track_rsp_in_ranges=all_exec,
            hash_tos_in_vm_ranges=True,
            dispatcher_ranges=all_exec,
            dispatcher_stack_window=16,
            dispatcher_stack_value_ranges=all_exec,
            custom_key_fn=custom_key_fn,
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_va=entry_va,
            entry_end_va=entry_va + 5,
            vm_ranges=all_exec,
            native_call_ranges=(),
            custom_call_fn=call_boundary_fn,
        ),
        max_nodes=350000,
        max_node_revisits=64,
        max_node_splits=128,
        optimize=True,
    )

    scalar_opt = (
        "function(scalarizer,sroa,early-cse,sccp,gvn,correlated-propagation,"
        "jump-threading,instcombine<no-verify-fixpoint>,dse,adce,simplifycfg)"
    )

    res: karyo.ConcolicResult | None = None
    next_site_targets: dict[int, list[int]] | None = None
    prev_ir_len = -1
    prev_open_sites = -1
    prev_from_sig: tuple[tuple[int, tuple[int, ...]], ...] | None = None

    with proj.experiment("eac_devirt") as exp:
        for rnd in range(max(1, args.resolve_rounds)):
            t_rnd = time.perf_counter()
            if res is None:
                res = proj.explore_concolic(cfg)
            else:
                res = proj.explore_concolic(
                    cfg,
                    resume_from=res,
                    resume_ir=res.ir,
                    site_targets=next_site_targets,
                )

            # Unpack SLP vectors, fold EAC SplitMix64 opaque predicates (Stage 0 -> Stage 1)
            # BEFORE running heavier algebraic passes like `mba_simplify`, then prune switches.
            res.ir.run_passes("function(scalarizer,instcombine<no-verify-fixpoint>,early-cse,dce)")
            res.ir.run_passes("cleanup_split_phis,partial_reg_cleanup")

            f0 = fold_eac_splitmix_predicates(res.ir, proj.image_base, vm_hi, allow_phi_taint=False)
            if f0:
                res.ir.run_passes(scalar_opt)
            f1_total = 0
            for _ in range(3):
                f1 = fold_eac_splitmix_predicates(res.ir, proj.image_base, vm_hi, allow_phi_taint=True)
                if f1 == 0:
                    break
                f1_total += f1
                res.ir.run_passes(scalar_opt)

            res.ir.run_passes("mba_simplify")
            pruned = res.ir.prune_covered_switches()
            if pruned:
                res.ir.run_passes("function(simplifycfg,adce,dce)")

            ok, err = res.ir.verify()
            if not ok:
                print(f"Error: LLVM IR verification failed: {err}", file=sys.stderr)
                sys.exit(1)

            ir_lines = res.ir.text.splitlines()
            open_sites = len(res.jump_indirect_sites)
            print(
                f"[round {rnd}] {time.perf_counter() - t_rnd:.2f}s: "
                f"nodes={res.nodes_emitted}, vstates={res.unique_vstates}, "
                f"ext_calls={res.external_calls}, vm_exits={res.vm_exits}, "
                f"ir_lines={len(ir_lines)}, open_sites={open_sites}, "
                f"folded_sm={f0}+{f1_total}, pruned_sw={pruned}, "
                f"caps=(revisit={res.revisit_cap_hits},split={res.split_cap_hits},max={res.max_nodes_hits})"
            )
            non_internal_rets = [rs for rs in res.ret_sites if rs.outcome != "internal_ret"]
            if non_internal_rets:
                for rs in non_internal_rets:
                    delta_s = f"{rs.stack_top_delta:+#x}" if rs.stack_top_delta is not None else "sym"
                    tgt_s = f"{rs.target_va:#x}" if rs.target_va is not None else rs.target_expr_preview
                    print(
                        f"    [ret] {rs.ret_va:#x} (vpc={rs.from_vpc:#x}, "
                        f"rsp_delta={delta_s}, outcome={rs.outcome}, target={tgt_s})"
                    )

            if args.dump_ir:
                args.dump_ir.parent.mkdir(parents=True, exist_ok=True)
                args.dump_ir.write_text(res.ir.text)

            if open_sites == 0 or rnd + 1 >= args.resolve_rounds:
                break

            site_targets, vmexit_hits = harvest_site_targets(proj, res, text_lo, vm_hi)
            for sid, from_va, ret_stubs in vmexit_hits:
                print(f"    [!] site {sid} ({from_va:#x}) -> VMEXIT ret stub(s): {[hex(v) for v in ret_stubs]}")
            for sid, tgts in sorted(site_targets.items()):
                sinfo = next((s for s in res.jump_indirect_sites if s.site_id == sid), None)
                from_s = f"{sinfo.from_va:#x}" if sinfo else "?"
                print(f"    [+] site {sid} ({from_s}) -> {[hex(v) for v in tgts]}")

            if not site_targets:
                print("    No new site targets harvested; stopping.")
                for s in res.jump_indirect_sites[:10]:
                    print(
                        f"    [open] site={s.site_id} bb={s.block_name} from={s.from_va:#x} "
                        f"vpc={s.vpc:#x} rsp={s.rsp:#x} tgt={s.target_ssa_name}"
                    )
                break

            from_sig = tuple(
                sorted(
                    (
                        next((s.from_va for s in res.jump_indirect_sites if s.site_id == sid), 0),
                        tuple(tgts),
                    )
                    for sid, tgts in site_targets.items()
                )
            )
            if len(ir_lines) == prev_ir_len and open_sites == prev_open_sites and from_sig == prev_from_sig:
                print("    Converged (plateau reached on loop-back site); stopping.")
                break
            prev_ir_len = len(ir_lines)
            prev_open_sites = open_sites
            prev_from_sig = from_sig
            next_site_targets = site_targets

        assert res is not None
        res.ir.run_passes("default<O3>,function(scalarizer,instcombine<no-verify-fixpoint>,early-cse,dce,simplifycfg)")
        res.ir.run_passes("cleanup_split_phis,partial_reg_cleanup,mba_simplify")
        if res.ir.prune_covered_switches():
            res.ir.run_passes("function(simplifycfg,adce,dce)")
        ok, err = res.ir.verify()
        assert ok, f"Final IR verification failed: {err}"

        fn = proj.add_function(entry_va, name=cfg.func_name)
        fn.replace_ir(res.ir)
        exp.commit("eac_driver_entry_devirt")

    assert res is not None
    ir_text = res.ir.text
    ir_lines = ir_text.splitlines()
    calls = sorted({f"sub_{va:x}" for va in res.ir.external_call_targets})
    print(f"    Recovered external call targets ({len(calls)}): {', '.join(calls)}")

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
