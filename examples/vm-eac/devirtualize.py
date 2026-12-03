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
       - `custom_key_fn` hashing `[r12 + 0x198]` and `[r12 + 0x199]` unconditionally
         (keeps callers of EAC's shared `VM_READ_*_SAFE` / `VM_WRITE_*_SAFE` helpers separate
         even when `[r12 + 0x190]` holds a symbolic pointer)
       - `dispatcher_stack_window = 16` (disambiguates callers of EAC's shared context
         save/restore helpers)
  4. Runs an optional multi-step Python target-harvesting pipeline (`--resolve-rounds`)
     that parses EAC's scalar and SLP-vectorized `<2 x i64>` multi-way `select` dispatchers
     from the lifted IR and feeds valid EAC stub targets back via `force_succ`.
  5. Verifies the resulting LLVM IR module and optionally writes `.ll`, COFF `.obj`,
     or a patched `.sys` binary.
"""
from __future__ import annotations

import argparse
import re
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
    primary_vm = max(vm_candidates, key=lambda r: r[1] - r[0])
    return text_range, primary_vm, all_exec


def fold_eac_hash_predicates(
    ir_text: str,
    image_lo: int = 0x140000000,
    image_hi: int = 0x143000000,
    fold_chaff_phis: bool = False,
    allow_phi_taint: bool = True,
) -> str:
    """Fold EAC's SplitMix64 64-bit / 128-bit hash-collision opaque predicates:
    - `icmp eq i64 %hash, <64-bit hash>` -> `false`
    - `icmp ne i64 %hash, <64-bit hash>` -> `true`
    - `<2 x i64>` SLP-vectorized equivalents -> `<false, false>` / `<true, true>`
    Requires `%hash` to both:
      1. Originate from EAC's SplitMix64 mixer (variable right-shift `lshr ..., %shift`), AND
      2. Be tainted by a runtime external input (`%rcx`/`%rdx`/`%r8`/`%r9`, external `call`
         return, or dynamic/non-image `addrspace(1)` load like `KUSER_SHARED_DATA`).
    This preserves untainted SplitMix64 loop-termination / state-machine checks on induction
    `phi` variables (e.g. `i == 27` in LCG buffer decryptors) while folding all opaque predicates!
    """
    m64 = 0xFFFFFFFFFFFFFFFF
    lines = ir_text.splitlines()
    defs: dict[str, str] = {}
    for ln in lines:
        if m := re.match(r"\s+(%\S+)\s*=\s*(.+)", ln):
            defs[m.group(1)] = m.group(2)

    memo_sm: dict[str, bool] = {}

    def has_splitmix_hash(tok: str, visiting: set[str] | None = None, depth: int = 0) -> bool:
        if depth > 12 or not tok.startswith("%"):
            return False
        if tok in memo_sm and (depth == 0 or not defs.get(tok, "").startswith("phi ")):
            return memo_sm[tok]
        if visiting is None:
            visiting = set()
        if tok in visiting:
            return False
        visiting.add(tok)
        rhs = defs.get(tok, "")
        if rhs.startswith(("load ", "call ")):
            res = False
        elif rhs.startswith("phi "):
            if depth == 0 and fold_chaff_phis:
                rhs_clean = re.sub(r",\s*%[^\s,\]]+", "", rhs)
                res = any(
                    sub != tok and has_splitmix_hash(sub, visiting, depth + 1)
                    for sub in re.findall(r"%[^\s,>)\]]+", rhs_clean)
                )
            else:
                res = False
        elif re.match(r"lshr (?:<\d+ x i64>|i64) \S+,\s*%\S+", rhs):
            res = True
        else:
            res = any(
                sub != tok and has_splitmix_hash(sub, visiting, depth + 1)
                for sub in re.findall(r"%[^\s,>)\]]+", rhs)
            )
        visiting.remove(tok)
        if depth == 0 or not rhs.startswith("phi "):
            memo_sm[tok] = res
        return res

    def get_alloca_slot(ptr: str) -> tuple[str, int | None]:
        cur = ptr
        off = 0
        has_off = True
        for _ in range(4):
            rhs = defs.get(cur, "")
            if rhs.startswith("getelementptr "):
                if m := re.search(r"ptr (%[^\s,]+),\s*i\d+\s+(-?\d+)\s*$", rhs):
                    cur = m.group(1)
                    off += int(m.group(2))
                    continue
                if m := re.search(r"ptr (%[^\s,]+)", rhs):
                    cur = m.group(1)
                    has_off = False
                    continue
            break
        return (cur, off if has_off else None)

    # O(V + E) lane-aware forward data-taint BFS from external runtime inputs (`%rcx`/`%rdx`/`%r8`/`%r9`,
    # external calls, and dynamic/non-image `addrspace(1)` loads). Tracks `(tok, lane)` for `<2 x i64>`
    # SLP vectors so LLVM packing one tainted opaque-predicate hash and one untainted loop-bound hash
    # into a single `<2 x i64>` vector never cross-taints the untainted lane.
    uses: dict[object, list[object]] = {}
    tainted: set[object] = {("%rcx", 0), ("%rdx", 0), ("%r8", 0), ("%r9", 0)}
    work: list[object] = list(tainted)

    def _mark_tainted(node: object) -> None:
        if node not in tainted:
            tainted.add(node)
            work.append(node)

    for ln in lines:
        if m := re.match(r"\s+store .+ (%[^\s,]+),\s*ptr (%[^\s,]+)", ln):
            val, ptr = m.groups()
            slot = ("slot", get_alloca_slot(ptr))
            uses.setdefault((val, 0), []).append(slot)
            uses.setdefault((val, 1), []).append(slot)

    # Compute SSA cycle reachability (`in_cyclic_cone`) via iterative Tarjan SCC so taint-based
    # opaque-predicate folding (`-> false`) NEVER touches a loop-variant condition (preventing
    # dead upstream opaque-predicate arms from turning terminating loops into `noreturn` loops).
    adj_fwd: dict[str, list[str]] = {}
    adj_ops: dict[str, list[str]] = {}
    for tok, rhs in defs.items():
        if rhs.startswith(("load ", "call ", "icmp ")):
            continue
        ops_s = re.sub(r",\s*%[^\s,\]]+", "", rhs)
        subs = [s for s in re.findall(r"%[^\s,>)\]]+", ops_s) if s != tok and s in defs]
        adj_ops[tok] = subs
        for s in subs:
            adj_fwd.setdefault(s, []).append(tok)

    scc_idx = 0
    t_index: dict[str, int] = {}
    t_low: dict[str, int] = {}
    on_stk: set[str] = set()
    t_stk: list[str] = []
    in_cyclic_cone: set[str] = set()
    for start_tok in defs:
        if start_tok in t_index:
            continue
        dfs_stk: list[tuple[str, int]] = [(start_tok, 0)]
        while dfs_stk:
            v, pi = dfs_stk[-1]
            if pi == 0:
                t_index[v] = t_low[v] = scc_idx
                scc_idx += 1
                t_stk.append(v)
                on_stk.add(v)
            nbrs = adj_ops.get(v, ())
            if pi < len(nbrs):
                dfs_stk[-1] = (v, pi + 1)
                w = nbrs[pi]
                if w not in t_index:
                    dfs_stk.append((w, 0))
                elif w in on_stk:
                    if t_index[w] < t_low[v]:
                        t_low[v] = t_index[w]
            else:
                dfs_stk.pop()
                if dfs_stk:
                    pv = dfs_stk[-1][0]
                    if t_low[v] < t_low[pv]:
                        t_low[pv] = t_low[v]
                if t_low[v] == t_index[v]:
                    comp: list[str] = []
                    while True:
                        w = t_stk.pop()
                        on_stk.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1:
                        in_cyclic_cone.update(comp)

    for tok, rhs in defs.items():
        if rhs.startswith("icmp ") or (not allow_phi_taint and rhs.startswith("phi ")):
            continue
        if rhs.startswith(("call ", "tail call ")) and "@llvm." not in rhs:
            _mark_tainted((tok, 0))
            _mark_tainted((tok, 1))
            continue
        if rhs.startswith("load ") and "addrspace(1)" in rhs:
            if m_va := re.search(r"inttoptr \(i64 (-?\d+) to ptr addrspace\(1\)\)", rhs):
                va = int(m_va.group(1)) & m64
                is_ext_load = not (image_lo <= va < image_hi)
            else:
                is_ext_load = True
            if is_ext_load:
                _mark_tainted((tok, 0))
                _mark_tainted((tok, 1))
            continue
        if rhs.startswith("load ") and "ptr %" in rhs:
            m2 = re.search(r"ptr (%[^\s,]+)", rhs)
            if m2:
                slot = ("slot", get_alloca_slot(m2.group(1)))
                uses.setdefault(slot, []).append((tok, 0))
                uses.setdefault(slot, []).append((tok, 1))
            continue
        if m_ins := re.match(r"insertelement <2 x i\d+> ([^,]+),\s*i\d+ ([^,]+),\s*i\d+ ([01])", rhs):
            base_s, elt_s, idx_s = m_ins.group(1).strip(), m_ins.group(2).strip(), int(m_ins.group(3))
            if elt_s.startswith("%") and elt_s != tok:
                uses.setdefault((elt_s, 0), []).append((tok, idx_s))
            if base_s.startswith("%") and base_s != tok:
                uses.setdefault((base_s, 1 - idx_s), []).append((tok, 1 - idx_s))
            continue
        if m_shf := re.match(
            r"shufflevector <2 x i\d+> ([^,]+),\s*<2 x i\d+> ([^,]+),\s*<2 x i32> (zeroinitializer|<i32 [^>]+>)",
            rhs,
        ):
            v1_s, v2_s, msk_s = m_shf.group(1).strip(), m_shf.group(2).strip(), m_shf.group(3)
            if msk_s == "zeroinitializer":
                idxs = [0, 0]
            else:
                parts = [p.strip().split()[-1] for p in msk_s.strip("<>").split(",")]
                idxs = [int(p) if p.isdigit() else -1 for p in parts[:2]]
            for out_ln, src_i in enumerate(idxs):
                if src_i in (0, 1) and v1_s.startswith("%") and v1_s != tok:
                    uses.setdefault((v1_s, src_i), []).append((tok, out_ln))
                elif src_i in (2, 3) and v2_s.startswith("%") and v2_s != tok:
                    uses.setdefault((v2_s, src_i - 2), []).append((tok, out_ln))
            continue
        if m_ext := re.match(r"extractelement <2 x i\d+> (%\S+),\s*i\d+ ([01])", rhs):
            v_s, idx_s = m_ext.group(1), int(m_ext.group(2))
            if v_s != tok:
                uses.setdefault((v_s, idx_s), []).append((tok, 0))
            continue
        is_vec = "<2 x i" in rhs
        if m_sel := re.match(r"select (?:<2 x i1> [^,]+(?:, [^>]+>)?|i1 \S+),\s*(.+)$", rhs):
            ops_str = m_sel.group(1)
        else:
            ops_str = re.sub(r",\s*%[^\s,\]]+", "", rhs)
        for sub in re.findall(r"%[^\s,>)\]]+", ops_str):
            if sub != tok:
                uses.setdefault((sub, 0), []).append((tok, 0))
                if is_vec:
                    uses.setdefault((sub, 1), []).append((tok, 1))

    while work:
        cur = work.pop()
        for nxt in uses.get(cur, ()):
            if nxt not in tainted:
                tainted.add(nxt)
                work.append(nxt)

    def is_hash_const_val(c_str: str) -> bool:
        c = int(c_str)
        u = c & m64
        lo32 = u & 0xFFFFFFFF
        if lo32 in (0, 0xFFFFFFFF):
            return False
        pc = u.bit_count()
        return abs(c) >= (1 << 34) and 10 <= pc <= 54

    def collect_finite_phi_consts(root_tok: str, max_vals: int = 16) -> list[int] | None:
        """If `root_tok` is a non-inductive join `phi` (or `select` tree) whose incoming arms all
        evaluate to concrete 64-bit constants, return the deduplicated list of concrete values."""
        seen_toks: set[str] = set()

        def _rec(t: str, depth: int) -> list[int] | None:
            t = t.strip()
            if re.fullmatch(r"-?\d+", t):
                return [int(t) & m64]
            if depth > 6 or not t.startswith("%") or t in seen_toks:
                return None
            rhs = defs.get(t, "")
            if rhs.startswith("phi i64 "):
                seen_toks.add(t)
                arms = re.findall(r"\[\s*([^,\]]+),\s*%[^\]]+\s*\]", rhs)
                if not arms:
                    seen_toks.remove(t)
                    return None
                acc: list[int] = []
                for vs in arms:
                    sub = _rec(vs, depth + 1)
                    if sub is None:
                        seen_toks.remove(t)
                        return None
                    for v in sub:
                        if v not in acc:
                            acc.append(v)
                    if len(acc) > max_vals:
                        seen_toks.remove(t)
                        return None
                seen_toks.remove(t)
                return acc
            if m_sl := re.match(r"select i1 %\S+,\s*i64 ([^,]+),\s*i64 ([^,\s]+)", rhs):
                seen_toks.add(t)
                a = _rec(m_sl.group(1), depth + 1)
                b = _rec(m_sl.group(2), depth + 1)
                seen_toks.remove(t)
                if a is None or b is None:
                    return None
                acc = list(a)
                for v in b:
                    if v not in acc:
                        acc.append(v)
                return acc if len(acc) <= max_vals else None
            return None

        return _rec(root_tok, 0)

    def eval_untainted_phi_splitmix(
        op_tok: str, target_consts: list[int]
    ) -> tuple[str, int] | str | list[tuple[str, int] | str | None] | None:
        """For an untainted SplitMix64 expression `op_tok` driven by a single concrete-seeded
        loop `phi` OR a finite-constant post-branch join `phi`:
          - Scalar (`len(target_consts) == 1`):
            returns `"const_false"`, `"const_true"`, `(phi_tok, match_val)`, or `None`.
          - Vector `<2 x i64>` (`len(target_consts) == 2`):
            returns `[lane0_res, lane1_res]` where each lane is `"const_false"`, `"const_true"`,
            `(phi_tok, match_val)`, or `None` (or `"const_false"` if both lanes are `"const_false"`).
        """
        # Handle loop-carried hash PHIs: `%hphi = phi i64 [ C_init, %pre ], [ %hash_expr, %loop ]`
        # where `%hash_expr = splitmix(step(%idx_phi))` -> `hphi == K` iff `idx_phi == step(val_match)`.
        carried_init: int | None = None
        eval_root = op_tok
        if defs.get(op_tok, "").startswith("phi i64 ") and collect_finite_phi_consts(op_tok) is None:
            h_arms = re.findall(r"\[\s*([^,\]]+),\s*(%[^\]]+)\s*\]", defs[op_tok])
            if len(h_arms) == 2:
                h_c0: int | None = None
                h_expr: str | None = None
                for vs, _ in h_arms:
                    vs = vs.strip()
                    if re.fullmatch(r"-?\d+", vs):
                        h_c0 = int(vs) & m64
                    elif vs.startswith("%"):
                        h_expr = vs
                if h_c0 is not None and h_expr is not None:
                    carried_init = h_c0
                    eval_root = h_expr

        # Collect pure-arithmetic DAG backward from eval_root stopping at `phi`s
        order: list[str] = []
        visited: set[str] = set()
        phis: set[str] = set()
        ok_dag = True

        def dfs_dag(tok: str) -> None:
            nonlocal ok_dag
            if not ok_dag or not tok.startswith("%") or tok in visited:
                return
            visited.add(tok)
            rhs = defs.get(tok, "")
            if rhs.startswith("phi i64 "):
                phis.add(tok)
                return
            if re.match(
                r"(?:add|sub|mul|xor|and|or|shl|lshr|insertelement|shufflevector|extractelement)(?: nuw| nsw| disjoint| exact)* ",
                rhs,
            ):
                for sub in re.findall(r"%[^\s,>)\]]+", rhs):
                    if sub != tok:
                        dfs_dag(sub)
                order.append(tok)
            else:
                ok_dag = False

        dfs_dag(eval_root)
        if not ok_dag or len(phis) != 1:
            return None
        phi_tok = next(iter(phis))

        # Check if `phi_tok` is a finite-constant join PHI (e.g. post-`if/else` diamond join)
        finite_join_vals = collect_finite_phi_consts(phi_tok) if carried_init is None else None

        c0: int | None = None
        step_fn = None
        if finite_join_vals is None:
            phi_rhs = defs[phi_tok]
            arms = re.findall(r"\[\s*([^,\]]+),\s*(%[^\]]+)\s*\]", phi_rhs)
            if len(arms) != 2:
                return None
            step_tok: str | None = None
            for val_s, bb_s in arms:
                val_s = val_s.strip()
                if re.fullmatch(r"-?\d+", val_s):
                    c0 = int(val_s) & m64
                elif val_s.startswith("%"):
                    vrhs = defs.get(val_s, "")
                    if c0 is None and (m_csel := re.match(r"select i1 %\S+,\s*i64 (-?\d+),\s*i64 ", vrhs)):
                        c0 = int(m_csel.group(1)) & m64
                    elif c0 is None and (m_csel := re.match(r"select i1 %\S+,\s*i64 %\S+,\s*i64 (-?\d+)\s*$", vrhs)):
                        c0 = int(m_csel.group(1)) & m64
                    else:
                        step_tok = val_s
            if c0 is None or step_tok is None:
                return None

            def find_step_fn(tok: str, depth: int = 0):
                if depth > 4 or not tok.startswith("%"):
                    return None
                srhs = defs.get(tok, "")
                if m_st := re.match(
                    rf"(add|sub|mul|xor|lshr|shl)(?: nuw| nsw| exact)* i64 {re.escape(phi_tok)},\s*(-?\d+)\s*$",
                    srhs,
                ):
                    sop, sc = m_st.group(1), int(m_st.group(2)) & m64
                    if sop == "add":
                        return lambda v, k=sc: (v + k) & m64
                    if sop == "sub":
                        return lambda v, k=sc: (v - k) & m64
                    if sop == "mul":
                        return lambda v, k=sc: (v * k) & m64
                    if sop == "xor":
                        return lambda v, k=sc: v ^ k
                    if sop == "lshr":
                        return lambda v, k=sc: (v >> (k & 63)) & m64
                    if sop == "shl":
                        return lambda v, k=sc: (v << (k & 63)) & m64
                if m_sl := re.match(r"select i1 %\S+,\s*i64 ([^,]+),\s*i64 ([^,\s]+)", srhs):
                    return find_step_fn(m_sl.group(2).strip(), depth + 1) or find_step_fn(
                        m_sl.group(1).strip(), depth + 1
                    )
                return None

            step_fn = find_step_fn(step_tok)
            if step_fn is None:
                return None

        def gv(x: str, env: dict[str, int | tuple[int, int]]) -> int | tuple[int, int]:
            x = x.strip()
            if re.fullmatch(r"-?\d+", x):
                return int(x) & m64
            if x in ("poison", "undef"):
                return 0
            if x == "zeroinitializer":
                return (0, 0)
            if m_v := re.match(r"<i\d+ ([^,]+), i\d+ ([^>]+)>", x):
                a, b = gv(m_v.group(1), env), gv(m_v.group(2), env)
                return (a if isinstance(a, int) else 0, b if isinstance(b, int) else 0)
            return env.get(x, 0)

        def eval_at(pv: int) -> int | tuple[int, int] | None:
            env: dict[str, int | tuple[int, int]] = {phi_tok: pv}
            for t in order:
                rhs = defs[t]
                if m_b := re.match(
                    r"(add|sub|mul|and|or|xor|shl|lshr)(?: nuw| nsw| disjoint| exact)* i64 ([^,]+), ([^,\s]+)", rhs
                ):
                    op = m_b.group(1)
                    av, bv = gv(m_b.group(2), env), gv(m_b.group(3), env)
                    a = av if isinstance(av, int) else 0
                    b = bv if isinstance(bv, int) else 0
                    if op == "add":
                        env[t] = (a + b) & m64
                    elif op == "sub":
                        env[t] = (a - b) & m64
                    elif op == "mul":
                        env[t] = (a * b) & m64
                    elif op == "and":
                        env[t] = a & b
                    elif op == "or":
                        env[t] = a | b
                    elif op == "xor":
                        env[t] = a ^ b
                    elif op == "shl":
                        env[t] = (a << (b & 63)) & m64
                    elif op == "lshr":
                        env[t] = (a >> (b & 63)) & m64
                elif m_b := re.match(
                    r"(add|sub|mul|and|or|xor|shl|lshr)(?: nuw| nsw| disjoint| exact)* <2 x i64> ([^,]+(?:, [^>]+>)?), (.+)",
                    rhs,
                ):
                    op = m_b.group(1)
                    a, b = gv(m_b.group(2), env), gv(m_b.group(3), env)
                    if not isinstance(a, tuple):
                        a = (0, 0)
                    if not isinstance(b, tuple):
                        b = (0, 0)
                    lanes = []
                    for i in (0, 1):
                        if op == "add":
                            lanes.append((a[i] + b[i]) & m64)
                        elif op == "sub":
                            lanes.append((a[i] - b[i]) & m64)
                        elif op == "mul":
                            lanes.append((a[i] * b[i]) & m64)
                        elif op == "and":
                            lanes.append(a[i] & b[i])
                        elif op == "or":
                            lanes.append(a[i] | b[i])
                        elif op == "xor":
                            lanes.append(a[i] ^ b[i])
                        elif op == "shl":
                            lanes.append((a[i] << (b[i] & 63)) & m64)
                        elif op == "lshr":
                            lanes.append((a[i] >> (b[i] & 63)) & m64)
                    env[t] = (lanes[0], lanes[1])
                elif m_ie := re.match(r"insertelement <2 x i64> (<[^>]+>|%\S+|poison), i64 ([^,]+), i\d+ ([01])", rhs):
                    v, ev, idx = gv(m_ie.group(1), env), gv(m_ie.group(2), env), int(m_ie.group(3))
                    if not isinstance(v, tuple):
                        v = (0, 0)
                    e = ev if isinstance(ev, int) else 0
                    env[t] = (e, v[1]) if idx == 0 else (v[0], e)
                elif m_sv := re.match(
                    r"shufflevector <2 x i64> (%\S+), <2 x i64> (?:poison|%\S+), <2 x i32> (zeroinitializer|<i32 [^>]+>)",
                    rhs,
                ):
                    v = gv(m_sv.group(1), env)
                    if not isinstance(v, tuple):
                        v = (0, 0)
                    if m_sv.group(2) == "zeroinitializer":
                        env[t] = (v[0], v[0])
                    else:
                        idxs = [p.strip().split()[-1] for p in m_sv.group(2).strip("<>").split(",")]
                        env[t] = (
                            v[int(idxs[0])] if idxs[0].isdigit() and int(idxs[0]) < 2 else 0,
                            v[int(idxs[1])] if len(idxs) > 1 and idxs[1].isdigit() and int(idxs[1]) < 2 else 0,
                        )
                elif m_ee := re.match(r"extractelement <2 x i64> (%\S+), i\d+ ([01])", rhs):
                    v = gv(m_ee.group(1), env)
                    env[t] = v[int(m_ee.group(2))] if isinstance(v, tuple) else 0
                else:
                    return None
            return env.get(eval_root)

        if finite_join_vals is not None:
            domain_pairs: list[tuple[int, int]] = [(v, v) for v in finite_join_vals]
        else:
            assert c0 is not None and step_fn is not None
            domain_pairs = []
            cur_v = c0
            seen_vals: set[int] = set()
            for _ in range(512):
                if cur_v in seen_vals:
                    break
                seen_vals.add(cur_v)
                match_val = step_fn(cur_v) if carried_init is not None else cur_v
                domain_pairs.append((cur_v, match_val))
                cur_v = step_fn(cur_v)

        if len(target_consts) == 1:
            matches: list[int] = []
            if carried_init is not None and carried_init == target_consts[0] and c0 is not None:
                matches.append(c0)
            for in_v, m_v in domain_pairs:
                res_v = eval_at(in_v)
                if not isinstance(res_v, int):
                    return None
                if res_v == target_consts[0] and m_v not in matches:
                    matches.append(m_v)
            if not matches:
                return "const_false"
            if finite_join_vals is not None and len(matches) == len(finite_join_vals):
                return "const_true"
            if len(matches) == 1:
                return (phi_tok, matches[0])
            return None

        if len(target_consts) == 2:
            lane_matches: list[list[int]] = [[], []]
            for in_v, m_v in domain_pairs:
                res_v = eval_at(in_v)
                if not isinstance(res_v, tuple):
                    return None
                for li in (0, 1):
                    if res_v[li] == target_consts[li] and m_v not in lane_matches[li]:
                        lane_matches[li].append(m_v)
            lane_res: list[tuple[str, int] | str | None] = []
            for li in (0, 1):
                lm = lane_matches[li]
                if not lm:
                    lane_res.append("const_false")
                elif finite_join_vals is not None and len(lm) == len(finite_join_vals):
                    lane_res.append("const_true")
                elif len(lm) == 1:
                    lane_res.append((phi_tok, lm[0]))
                else:
                    lane_res.append(None)
            if lane_res[0] == "const_false" and lane_res[1] == "const_false":
                return "const_false"
            return lane_res
        return None

    out_lines: list[str] = []
    for ln in lines:
        if m := re.match(r"^(\s+)(%\S+)\s*=\s*icmp (eq|ne) i64 (%\S+),\s*(-?\d+)\s*$", ln):
            indent, lhs_def, pred, op_tok, c_str = m.groups()
            if has_splitmix_hash(op_tok) and is_hash_const_val(c_str):
                if (op_tok, 0) in tainted and op_tok not in in_cyclic_cone:
                    out_lines.append(f"{indent}{lhs_def} = icmp {pred} i64 0, 1")
                    continue
                if fold_chaff_phis:
                    ev = eval_untainted_phi_splitmix(op_tok, [int(c_str) & m64])
                    if ev == "const_false":
                        out_lines.append(f"{indent}{lhs_def} = icmp {pred} i64 0, 1")
                        continue
                    if ev == "const_true":
                        out_lines.append(f"{indent}{lhs_def} = icmp {pred} i64 0, 0")
                        continue
                    if isinstance(ev, tuple):
                        ptok, mval = ev
                        sval = mval - (1 << 64) if mval >= (1 << 63) else mval
                        out_lines.append(f"{indent}{lhs_def} = icmp {pred} i64 {ptok}, {sval}")
                        continue
        elif m := re.match(
            r"^(\s+)(%\S+)\s*=\s*icmp (eq|ne) <2 x i64> (%\S+),\s*<i64 (-?\d+),\s*i64 (-?\d+)>\s*$",
            ln,
        ):
            indent, lhs_def, pred, op_tok, c0, c1 = m.groups()
            if has_splitmix_hash(op_tok) and is_hash_const_val(c0) and is_hash_const_val(c1):
                t0 = (op_tok, 0) in tainted and op_tok not in in_cyclic_cone
                t1 = (op_tok, 1) in tainted and op_tok not in in_cyclic_cone
                if t0 and t1:
                    out_lines.append(
                        f"{indent}{lhs_def} = icmp {pred} <2 x i64> zeroinitializer, <i64 1, i64 1>"
                    )
                    continue
                if t0 or t1:
                    folded_lane = 0 if t0 else 1
                    const_b = "false" if pred == "eq" else "true"
                    raw_tmp = f"%__karyo_raw_{lhs_def[1:]}"
                    out_lines.append(f"{indent}{raw_tmp} = icmp {pred} <2 x i64> {op_tok}, <i64 {c0}, i64 {c1}>")
                    out_lines.append(
                        f"{indent}{lhs_def} = insertelement <2 x i1> {raw_tmp}, i1 {const_b}, i64 {folded_lane}"
                    )
                    continue
                if fold_chaff_phis:
                    ev = eval_untainted_phi_splitmix(op_tok, [int(c0) & m64, int(c1) & m64])
                    if ev == "const_false":
                        out_lines.append(
                            f"{indent}{lhs_def} = icmp {pred} <2 x i64> zeroinitializer, <i64 1, i64 1>"
                        )
                        continue
                    if isinstance(ev, list) and (ev[0] is not None or ev[1] is not None):
                        raw_tmp = f"%__karyo_raw_{lhs_def[1:]}"
                        cur_vec = raw_tmp
                        out_lines.append(f"{indent}{raw_tmp} = icmp {pred} <2 x i64> {op_tok}, <i64 {c0}, i64 {c1}>")
                        for li in (0, 1):
                            lres = ev[li]
                            if lres is None:
                                continue
                            nxt_vec = lhs_def if (li == 1 or ev[1] is None) else f"%__karyo_l0_{lhs_def[1:]}"
                            if lres == "const_false":
                                cb = "false" if pred == "eq" else "true"
                                out_lines.append(f"{indent}{nxt_vec} = insertelement <2 x i1> {cur_vec}, i1 {cb}, i64 {li}")
                            elif lres == "const_true":
                                cb = "true" if pred == "eq" else "false"
                                out_lines.append(f"{indent}{nxt_vec} = insertelement <2 x i1> {cur_vec}, i1 {cb}, i64 {li}")
                            elif isinstance(lres, tuple):
                                ptok, mval = lres
                                sval = mval - (1 << 64) if mval >= (1 << 63) else mval
                                sc_cmp = f"%__karyo_sc_{li}_{lhs_def[1:]}"
                                out_lines.append(f"{indent}{sc_cmp} = icmp {pred} i64 {ptok}, {sval}")
                                out_lines.append(
                                    f"{indent}{nxt_vec} = insertelement <2 x i1> {cur_vec}, i1 {sc_cmp}, i64 {li}"
                                )
                            cur_vec = nxt_vec
                        continue
        out_lines.append(ln)
    return "\n".join(out_lines) + "\n"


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
        # EAC VMEXIT ret stub: `mov rsp, r12; call <restore>; lea rsp, [rsp+0x1C0]; ret`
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


def _eval_boolean_domain_cone(
    defs: dict[str, str],
    root: str,
    strict_01: bool = False,
    exec_hi: int = 0,
    image_base: int = 0x140000000,
    allow_rva_shift: bool = False,
) -> set[int] | None:
    """Evaluate all feasible concrete `i64` outputs of `root` over `{0, 1}` boolean leaves.

    When `strict_01=True`, every leaf in `root`'s cone must be *provably* `{0, 1}` (via boolean
    instructions, bit-1 masks, `zext`, `{0, 1}`-preserving ops, or inductive `{0, 1}` PHIs);
    returns `None` if any leaf cannot be proven `{0, 1}` or if the cone is unsupported.
    """
    m64 = 0xFFFFFFFFFFFFFFFF
    if re.fullmatch(r"-?\d+", root.strip()):
        return {int(root.strip()) & m64}

    bool_re = re.compile(
        r"(icmp|and i1|or i1|xor i1|select i1 %\S+, i1|extractelement <\d+ x i1>|phi i1|"
        r"trunc i\d+ %\S+ to i1|and i\d+ %\S+, 1$|lshr i8 %\S+, 7$|lshr i32 %\S+, 31$|lshr i64 %\S+, 63$)"
    )

    def is_bool_def(tok: str) -> bool:
        return bool(bool_re.match(defs.get(tok, "")))

    memo_01: dict[str, bool] = {}

    def is_provably_01(tok: str, visiting: set[str] | None = None, depth: int = 0) -> bool:
        tok = tok.strip()
        if tok in ("0", "1", "false", "true"):
            return True
        if not tok.startswith("%") or depth > 16:
            return False
        if tok in memo_01:
            return memo_01[tok]
        if is_bool_def(tok):
            memo_01[tok] = True
            return True
        if visiting is None:
            visiting = set()
        if tok in visiting:
            return defs.get(tok, "").startswith("phi ")
        rhs = defs.get(tok, "")
        visiting.add(tok)
        res = False
        if m := re.match(r"(?:zext|trunc)(?: nneg| nuw| nsw)* i\d+ (%\S+) to i\d+$", rhs):
            res = is_provably_01(m.group(1), visiting, depth + 1)
        elif m := re.match(r"and i\d+ ([^,]+),\s*([^,\s]+)$", rhs):
            res = is_provably_01(m.group(1), visiting, depth + 1) or is_provably_01(
                m.group(2), visiting, depth + 1
            )
        elif m := re.match(r"(?:or|xor|mul)(?: nuw| nsw| disjoint)* i\d+ ([^,]+),\s*([^,\s]+)$", rhs):
            res = is_provably_01(m.group(1), visiting, depth + 1) and is_provably_01(
                m.group(2), visiting, depth + 1
            )
        elif m := re.match(r"select i1 %\S+,\s*i\d+ ([^,]+),\s*i\d+ ([^,\s]+)$", rhs):
            res = is_provably_01(m.group(1), visiting, depth + 1) and is_provably_01(
                m.group(2), visiting, depth + 1
            )
        elif rhs.startswith("phi i"):
            arms = [vs.strip() for vs, _ in re.findall(r"\[\s*([^,\]]+),\s*(%[^\]]+)\s*\]", rhs)]
            non_self = [a for a in arms if a != tok]
            res = bool(non_self) and all(is_provably_01(a, visiting, depth + 1) for a in non_self)
        visiting.remove(tok)
        if not visiting:
            memo_01[tok] = res
        return res

    order: list[str] = []
    visited: set[str] = set()
    leaves: list[tuple[str, int]] = []
    unsupported_cast = False

    def dfs(tok: str) -> None:
        nonlocal unsupported_cast
        tok = tok.strip()
        if not tok.startswith("%") or tok in visited:
            return
        visited.add(tok)
        rhs = defs.get(tok, "")
        if is_bool_def(tok):
            leaves.append((tok, 1))
            return
        if m := re.match(r"select i1 (%\S+), i(\d+) ([^,]+), i\d+ ([^,\s]+)", rhs):
            if int(m.group(2)) == 1:
                leaves.append((tok, 1))
                return
            leaves.append((m.group(1), 1))
            dfs(m.group(3))
            dfs(m.group(4))
            order.append(tok)
        elif m := re.match(r"select <2 x i1> (%\S+), <2 x i\d+> ([^,]+(?:, [^>]+>)?), <2 x i\d+> (.+)", rhs):
            leaves.append((m.group(1), 2))
            for op in re.findall(r"%[^\s,>)\]]+", m.group(2) + " " + m.group(3)):
                dfs(op)
            order.append(tok)
        elif re.match(r"(add|sub|mul|and|or|xor|shl|lshr)(?: nuw| nsw| disjoint)* (?:i\d+|<2 x i\d+>) ", rhs):
            if strict_01 and is_provably_01(tok):
                leaves.append((tok, 1))
                return
            for op in re.findall(r"%[^\s,>)\]]+", rhs):
                dfs(op)
            order.append(tok)
        elif re.match(r"(extractelement|insertelement|shufflevector|freeze) ", rhs):
            for op in re.findall(r"%[^\s,>)\]]+", rhs):
                dfs(op)
            order.append(tok)
        elif m := re.match(r"(zext|trunc|sext)(?: nneg| nuw| nsw)* <2 x i\d+> (%\S+) to <2 x i\d+>", rhs):
            dfs(m.group(2))
            order.append(tok)
        elif m := re.match(r"(zext|trunc|sext)(?: nneg| nuw| nsw)* i\d+ (%\S+) to i\d+", rhs):
            sub = m.group(2)
            if strict_01 and is_provably_01(tok):
                leaves.append((tok, 1))
                return
            if (
                sub in defs
                and not is_bool_def(sub)
                and re.match(
                    r"(add|sub|mul|select|extractelement|insertelement|shufflevector|"
                    r"zext|trunc|sext|and|or|xor|shl|lshr|freeze) ",
                    defs[sub],
                )
            ):
                dfs(sub)
                order.append(tok)
            elif m.group(1) != "sext" and is_provably_01(sub):
                leaves.append((tok, 1))
            elif not strict_01 and m.group(1) != "sext":
                leaves.append((tok, 1))
            else:
                unsupported_cast = True
                leaves.append((tok, 0))
        elif is_provably_01(tok):
            leaves.append((tok, 1))
        else:
            leaves.append((tok, 0))

    dfs(root)
    if strict_01 and unsupported_cast:
        return None

    bool_lvs: list[tuple[str, int]] = []
    unk_lvs: list[str] = []
    seen_lv: set[str] = set()
    for k, w in leaves:
        if k in seen_lv:
            continue
        seen_lv.add(k)
        if w > 0:
            bool_lvs.append((k, w))
        else:
            unk_lvs.append(k)

    tot_bits = sum(w for _, w in bool_lvs)
    if strict_01:
        if unk_lvs or tot_bits > 14:
            return None
        all_bool = bool_lvs
    elif len(unk_lvs) <= 10 and tot_bits + len(unk_lvs) <= 14:
        all_bool = bool_lvs + [(k, 1) for k in unk_lvs]
    elif tot_bits <= 14 and not unk_lvs:
        all_bool = bool_lvs
    else:
        return None

    nb = sum(w for _, w in all_bool)
    outs: set[int] = set()
    max_rva = exec_hi - image_base if exec_hi > image_base else 0

    for bits in range(1 << nb):
        env: dict[str, int | tuple[int, int]] = {}
        bpos = 0
        for k, w in all_bool:
            if w == 1:
                env[k] = (bits >> bpos) & 1
            else:
                env[k] = ((bits >> bpos) & 1, (bits >> (bpos + 1)) & 1)
            bpos += w

        def gv(x: str) -> int | tuple[int, int]:
            x = x.strip()
            if re.fullmatch(r"-?\d+", x):
                return int(x) & m64
            if x in ("poison", "undef", "false"):
                return 0
            if x == "zeroinitializer":
                return (0, 0)
            if x == "true":
                return 1
            if m := re.match(r"<i\d+ ([^,]+), i\d+ ([^>]+)>", x):
                a, b = gv(m.group(1)), gv(m.group(2))
                return (a if isinstance(a, int) else 0, b if isinstance(b, int) else 0)
            return env.get(x, 0)

        ok = True
        for t in order:
            rhs = defs[t]
            if m := re.match(r"select i1 (%\S+), i\d+ ([^,]+), i\d+ ([^,\s]+)", rhs):
                env[t] = gv(m.group(2)) if gv(m.group(1)) else gv(m.group(3))
            elif m := re.match(
                r"select <2 x i1> (%\S+), <2 x i\d+> ([^,]+(?:, [^>]+>)?), <2 x i\d+> (.+)", rhs
            ):
                c, a, b = gv(m.group(1)), gv(m.group(2)), gv(m.group(3))
                if not isinstance(c, tuple):
                    c = (0, 0)
                if not isinstance(a, tuple):
                    a = (0, 0)
                if not isinstance(b, tuple):
                    b = (0, 0)
                env[t] = (a[0] if c[0] else b[0], a[1] if c[1] else b[1])
            elif m := re.match(
                r"(add|sub|mul|and|or|xor|shl|lshr)(?: nuw| nsw| disjoint)* i(\d+) ([^,]+), ([^,\s]+)", rhs
            ):
                op, bw = m.group(1), int(m.group(2))
                av, bv = gv(m.group(3)), gv(m.group(4))
                a = (av if isinstance(av, int) else 0) & ((1 << bw) - 1)
                b = (bv if isinstance(bv, int) else 0) & ((1 << bw) - 1)
                msk = (1 << bw) - 1
                if op == "add":
                    env[t] = (a + b) & msk
                elif op == "sub":
                    env[t] = (a - b) & msk
                elif op == "mul":
                    env[t] = (a * b) & msk
                elif op == "and":
                    env[t] = a & b
                elif op == "or":
                    env[t] = a | b
                elif op == "xor":
                    env[t] = a ^ b
                elif op == "shl":
                    env[t] = (a << (b & (bw - 1))) & msk
                elif op == "lshr":
                    env[t] = (a >> (b & (bw - 1))) & msk
            elif m := re.match(r"(add|sub|mul)(?: nuw| nsw)* <2 x i(\d+)> ([^,]+(?:, [^>]+>)?), (.+)", rhs):
                op, bw = m.group(1), int(m.group(2))
                a, b = gv(m.group(3)), gv(m.group(4))
                if not isinstance(a, tuple):
                    a = (0, 0)
                if not isinstance(b, tuple):
                    b = (0, 0)
                msk = (1 << bw) - 1
                if op == "add":
                    env[t] = ((a[0] + b[0]) & msk, (a[1] + b[1]) & msk)
                elif op == "sub":
                    env[t] = ((a[0] - b[0]) & msk, (a[1] - b[1]) & msk)
                else:
                    env[t] = ((a[0] * b[0]) & msk, (a[1] * b[1]) & msk)
            elif m := re.match(r"extractelement <2 x i\d+> (%\S+), i\d+ ([01])", rhs):
                v = gv(m.group(1))
                env[t] = v[int(m.group(2))] if isinstance(v, tuple) else 0
            elif m := re.match(r"insertelement <2 x i\d+> (<[^>]+>|%\S+), i\d+ ([^,]+), i\d+ ([01])", rhs):
                v, ev, idx = gv(m.group(1)), gv(m.group(2)), int(m.group(3))
                if not isinstance(v, tuple):
                    v = (0, 0)
                e = ev if isinstance(ev, int) else 0
                env[t] = (e, v[1]) if idx == 0 else (v[0], e)
            elif m := re.match(
                r"shufflevector <2 x i\d+> (%\S+), <2 x i\d+> (?:poison|%\S+), <2 x i32> (zeroinitializer|<i32 [^>]+>)",
                rhs,
            ):
                v = gv(m.group(1))
                if not isinstance(v, tuple):
                    v = (0, 0)
                if m.group(2) == "zeroinitializer":
                    env[t] = (v[0], v[0])
                else:
                    idxs = [p.strip().split()[-1] for p in m.group(2).strip("<>").split(",")]
                    env[t] = (
                        v[int(idxs[0])] if idxs[0].isdigit() and int(idxs[0]) < 2 else 0,
                        v[int(idxs[1])] if len(idxs) > 1 and idxs[1].isdigit() and int(idxs[1]) < 2 else 0,
                    )
            elif m := re.match(
                r"(zext|trunc|sext)(?: nneg| nuw| nsw)* <2 x i(\d+)> (%\S+) to <2 x i(\d+)>", rhs
            ):
                op, sbw, subv, dbw = m.group(1), int(m.group(2)), gv(m.group(3)), int(m.group(4))
                if not isinstance(subv, tuple):
                    subv = (0, 0)
                smsk, dmsk = (1 << sbw) - 1, (1 << dbw) - 1
                lanes = []
                for lv in subv:
                    v0 = lv & smsk
                    if op == "sext" and (v0 & (1 << (sbw - 1))):
                        v0 |= (~smsk) & dmsk
                    lanes.append(v0 & dmsk)
                env[t] = (lanes[0], lanes[1])
            elif m := re.match(r"(zext|trunc|sext)(?: nneg| nuw| nsw)* i(\d+) (%\S+) to i(\d+)", rhs):
                op, sbw, subv, dbw = m.group(1), int(m.group(2)), gv(m.group(3)), int(m.group(4))
                sub = subv if isinstance(subv, int) else 0
                smsk, dmsk = (1 << sbw) - 1, (1 << dbw) - 1
                sub &= smsk
                if op == "sext" and (sub & (1 << (sbw - 1))):
                    sub |= (~smsk) & dmsk
                env[t] = sub & dmsk
            elif m := re.match(r"freeze \S+ (%\S+)", rhs):
                env[t] = gv(m.group(1))
            else:
                ok = False
                break
        if not ok:
            return None if strict_01 else set()
        v = gv(root)
        if isinstance(v, int):
            outs.add(v)
            if (allow_rva_shift or not strict_01) and 0x1000 <= v < max_rva:
                outs.add(image_base + v)
    return outs


def prune_covered_switches(ir_text: str) -> str:
    """Redirect `switch` default `.fswdef` edges when every provable `{0, 1}`-cone output of
    the switch operand is already covered by an explicit `switch` case, removing the promoted
    case arm(s) so successor edge multiplicity and PHI nodes remain 100% valid."""
    m64 = 0xFFFFFFFFFFFFFFFF
    lines = ir_text.splitlines()
    defs: dict[str, str] = {}
    for ln in lines:
        if m := re.match(r"\s+(%\S+)\s*=\s*(.+)", ln):
            defs[m.group(1)] = m.group(2)

    # Ensure `.fswdef` target blocks have no PHI nodes before detaching an edge from them
    lbl_has_phi: dict[str, bool] = {}
    cur_b: str | None = None
    for ln in lines:
        if m_b := re.match(r"^([A-Za-z0-9_.\-]+):(?:\s*;.*)?$", ln):
            cur_b = m_b.group(1)
            lbl_has_phi[cur_b] = False
        elif cur_b is not None and re.match(r"^\s+%\S+\s*=\s*phi ", ln):
            lbl_has_phi[cur_b] = True

    changed = False
    out_lines: list[str] = []
    i = 0
    while i < len(lines):
        if m_sw := re.match(r"^(\s*switch i64 )(%\S+)(,\s*label %)(\S+)(\s*\[.*)$", lines[i]):
            sw_pfx, sw_var, lbl_sep, def_lbl, sw_sfx = m_sw.groups()
            j = i + 1
            cases: list[tuple[int, int, str]] = []
            while j < len(lines) and "]" not in lines[j]:
                if mc := re.search(r"i64 (-?\d+),\s*label %([^\s\]]+)", lines[j]):
                    cases.append((j, int(mc.group(1)) & m64, mc.group(2)))
                j += 1
            if cases and def_lbl.endswith("fswdef") and not lbl_has_phi.get(def_lbl, False):
                vals = _eval_boolean_domain_cone(defs, sw_var, strict_01=True)
                case_map = {cv: clbl for _, cv, clbl in cases}
                if vals and vals <= set(case_map.keys()):
                    fallback_lbl = case_map[min(vals)]
                    if fallback_lbl != def_lbl:
                        drop_rows = {next(row_idx for row_idx, _, clbl in cases if clbl == fallback_lbl)}
                        out_lines.append(f"{sw_pfx}{sw_var}{lbl_sep}{fallback_lbl}{sw_sfx}")
                        for k in range(i + 1, min(j + 1, len(lines))):
                            if k not in drop_rows:
                                out_lines.append(lines[k])
                        changed = True
                        i = j + 1
                        continue
        out_lines.append(lines[i])
        i += 1

    return "\n".join(out_lines) + "\n" if changed else ir_text


def canonicalize_extern_subcalls(ir_text: str, is_external_sub_fn=None) -> str:
    """Rewrite constant `call i64 inttoptr (i64 <VA> to ptr)(...)` sites targeting known
    external subfunctions into direct 4-arg `@sub_<va:x>` calls with `!karyo.extern_syms`."""
    m64 = 0xFFFFFFFFFFFFFFFF
    lines = ir_text.splitlines()
    extern_vas: dict[int, str] = {}
    max_meta_id = -1
    for ln in lines:
        if m_meta := re.match(r'^!(\d+)\s*=\s*!\{!"(sub_[0-9a-fA-F]+)",\s*i64 (-?\d+)\}', ln):
            mid, sname, sva = int(m_meta.group(1)), m_meta.group(2), int(m_meta.group(3)) & m64
            extern_vas[sva] = sname
            max_meta_id = max(max_meta_id, mid)
        elif m_id := re.match(r"^!(\d+)\s*=", ln):
            max_meta_id = max(max_meta_id, int(m_id.group(1)))

    declared_subs = {
        m.group(1)
        for ln in lines
        if (m := re.match(r"^declare i64 @(sub_[0-9a-fA-F]+)\(", ln))
    }

    def _split_top_args(arg_str: str) -> list[str]:
        parts: list[str] = []
        depth = 0
        cur: list[str] = []
        for ch in arg_str:
            if ch in "([<":
                depth += 1
            elif ch in ")]>":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
            cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        return [p for p in parts if p]

    new_decls: list[str] = []
    new_metas: list[tuple[int, str, int]] = []
    changed = False
    out_lines: list[str] = []

    call_re = re.compile(
        r"^(\s*(?:%\S+\s*=\s*)?)(?:tail\s+)?call\s+i64\s+inttoptr\s*\(i64\s+(-?\d+)\s+to\s+ptr\)\((.*)\)(.*)$"
    )
    for ln in lines:
        if m := call_re.match(ln):
            prefix, va_s, args_s, suffix = m.groups()
            va = int(va_s) & m64
            sname = extern_vas.get(va)
            if sname is None and is_external_sub_fn is not None and is_external_sub_fn(va):
                sname = f"sub_{va:x}"
                extern_vas[va] = sname
                max_meta_id += 1
                new_metas.append((max_meta_id, sname, va))
            if sname is not None:
                cargs = _split_top_args(args_s)[:4]
                while len(cargs) < 4:
                    cargs.append("i64 0")
                if sname not in declared_subs:
                    declared_subs.add(sname)
                    new_decls.append(f"declare i64 @{sname}(i64, i64, i64, i64) local_unnamed_addr")
                out_lines.append(f"{prefix}call i64 @{sname}({', '.join(cargs)}){suffix}")
                changed = True
                continue
        out_lines.append(ln)

    if not changed:
        return ir_text

    if new_decls:
        ins_idx = next((idx for idx, l in enumerate(out_lines) if l.startswith("declare ")), len(out_lines))
        for d in new_decls:
            out_lines.insert(ins_idx, d)
            ins_idx += 1

    if new_metas:
        new_refs = ", ".join(f"!{mid}" for mid, _, _ in new_metas)
        found_sym_list = False
        for idx, l in enumerate(out_lines):
            if m_es := re.match(r"^!karyo\.extern_syms\s*=\s*!\{([^}]*)\}", l):
                existing = m_es.group(1).strip()
                comb = f"{existing}, {new_refs}" if existing else new_refs
                out_lines[idx] = f"!karyo.extern_syms = !{{{comb}}}"
                found_sym_list = True
                break
        if not found_sym_list:
            out_lines.append(f"!karyo.extern_syms = !{{{new_refs}}}")
        for mid, sname, va in new_metas:
            out_lines.append(f'!{mid} = !{{!"{sname}", i64 {va}}}')

    return "\n".join(out_lines) + "\n"


def extract_eac_jump_targets(
    proj: karyo.Project,
    ir_text: str,
    exec_lo: int,
    exec_hi: int,
    image_base: int = 0x140000000,
) -> dict[int, list[tuple[int, bool]]]:
    """Exact boolean leaf enumerator over remaining `karyo.jump_indirect` SSA slices
    (handles correlated `select`s, SLP `<2 x i64>`/`<2 x i32>` vectors, and RVA + ImageBase)."""
    lines = ir_text.splitlines()
    defs: dict[str, str] = {}
    for ln in lines:
        m = re.match(r"\s+(%\S+)\s*=\s*(.+)", ln)
        if m:
            defs[m.group(1)] = m.group(2)

    harvested: dict[int, list[tuple[int, bool]]] = {}
    for ln in lines:
        m = re.search(r"karyo\.jump_indirect\(i64 ([^,]+), i64 (\d+)\)", ln)
        if not m:
            continue
        tgt, from_va = m.group(1).strip(), int(m.group(2))
        vals = _eval_boolean_domain_cone(
            defs,
            tgt,
            strict_01=True,
            exec_hi=exec_hi,
            image_base=image_base,
            allow_rva_shift=True,
        )
        if not vals:
            continue
        valid: list[tuple[int, bool]] = []
        for va in sorted(vals):
            if exec_lo <= va < exec_hi:
                ok, is_ret = classify_eac_stub(proj, va)
                if ok:
                    valid.append((va, is_ret))
        if valid:
            prev = dict(harvested.get(from_va, []))
            for va, is_ret in valid:
                prev[va] = prev.get(va, False) or is_ret
            harvested[from_va] = sorted(prev.items())
    return harvested


def fold_concrete_loop_chaff(ir_text: str) -> str:
    """Dual-seed concrete simulation of self-loop basic blocks.

    Runs each self-loop block twice with two independent dummy seeds for unknown loads/inputs.
    Values identical across both runs are provably independent of runtime memory (e.g., after
    EAC's `(load - x) + x` algebraic cancellations). Any SplitMix64 `icmp` that never matches
    across all iterations until loop exit is folded to `false`/`true`, and any `switch` whose
    concrete trace only hits explicit cases is clamped so its dead `.fswdef` fallback vanishes.
    """
    m64 = 0xFFFFFFFFFFFFFFFF
    lines = ir_text.splitlines()
    blocks: list[tuple[str, int, int]] = []
    cur_lbl = None
    cur_start = 0
    for idx, ln in enumerate(lines):
        if m := re.match(r"^([A-Za-z0-9_.\-]+):(?:\s*;.*)?$", ln):
            if cur_lbl is not None:
                blocks.append((cur_lbl, cur_start, idx))
            cur_lbl = m.group(1)
            cur_start = idx + 1
        elif ln.startswith("}") and cur_lbl is not None:
            blocks.append((cur_lbl, cur_start, idx))
            cur_lbl = None

    defs: dict[str, str] = {}
    for ln in lines:
        if m := re.match(r"\s+(%\S+)\s*=\s*(.+)", ln):
            defs[m.group(1)] = m.group(2)

    memo_sm: dict[str, bool] = {}

    def has_sm(tok: str, visiting: set[str] | None = None, depth: int = 0) -> bool:
        if depth > 12 or not tok.startswith("%"):
            return False
        if tok in memo_sm and (depth == 0 or not defs.get(tok, "").startswith("phi ")):
            return memo_sm[tok]
        if visiting is None:
            visiting = set()
        if tok in visiting:
            return False
        visiting.add(tok)
        rhs = defs.get(tok, "")
        if rhs.startswith(("load ", "call ")):
            res = False
        elif rhs.startswith("phi "):
            if depth == 0:
                rhs_clean = re.sub(r",\s*%[^\s,\]]+", "", rhs)
                res = any(sub != tok and has_sm(sub, visiting, depth + 1) for sub in re.findall(r"%[^\s,>)\]]+", rhs_clean))
            else:
                res = False
        elif re.match(r"lshr (?:<\d+ x i64>|i64) \S+,\s*%\S+", rhs):
            res = True
        else:
            res = any(sub != tok and has_sm(sub, visiting, depth + 1) for sub in re.findall(r"%[^\s,>)\]]+", rhs))
        visiting.remove(tok)
        if depth == 0 or not rhs.startswith("phi "):
            memo_sm[tok] = res
        return res

    block_map: dict[str, tuple[int, int]] = {lbl: (s_idx, e_idx) for lbl, s_idx, e_idx in blocks}
    # Visit basic blocks in Reverse Post-Order (RPO) from the entry block so preheaders
    # always populate `global_env` before downstream loop headers, regardless of lexical order.
    if blocks:
        succs_map: dict[str, list[str]] = {}
        for b_lbl, bs, be in blocks:
            # Scan terminator lines at the end of the block for `label %target`
            tail_txt = "\n".join(lines[max(bs, be - 12) : be])
            succs_map[b_lbl] = [t for t in re.findall(r"label %([^\s,\]]+)", tail_txt) if t in block_map]
        vis_rpo: set[str] = set()
        post_order: list[str] = []
        # Iterative post-order DFS
        stk: list[tuple[str, bool]] = [(blocks[0][0], False)]
        while stk:
            u, done = stk.pop()
            if done:
                post_order.append(u)
                continue
            if u in vis_rpo:
                continue
            vis_rpo.add(u)
            stk.append((u, True))
            for v in reversed(succs_map.get(u, ())):
                if v not in vis_rpo:
                    stk.append((v, False))
        rpo_lbls = list(reversed(post_order)) + [b[0] for b in blocks if b[0] not in vis_rpo]
        blocks = [(u, block_map[u][0], block_map[u][1]) for u in rpo_lbls]

    # Map single-jump latch blocks (no PHIs, ending in `br label %hdr`, appearing AFTER `hdr` in RPO) -> hdr,
    # and propagate single-predecessor conditional edge facts (`br i1 %c, label %T, label %F`).
    rpo_pos: dict[str, int] = {b_lbl: idx for idx, (b_lbl, _, _) in enumerate(blocks)}
    latch_to_hdr: dict[str, str] = {}
    latch_insts_map: dict[str, list[tuple[int, str, str]]] = {}
    succs_by_lbl: dict[str, list[str]] = {}
    preds_by_lbl: dict[str, list[str]] = {}
    cond_br_by_lbl: dict[str, tuple[str, str, str]] = {}
    for b_lbl, bs, be in blocks:
        blns = lines[bs:be]
        tail_txt = "\n".join(lines[max(bs, be - 12) : be])
        succs = [t for t in re.findall(r"label %([^\s,\]]+)", tail_txt) if t in block_map]
        succs_by_lbl[b_lbl] = succs
        for s_lbl in succs:
            preds_by_lbl.setdefault(s_lbl, []).append(b_lbl)
        b_term = next((ln.strip() for ln in reversed(blns) if ln.strip() and not ln.strip().startswith(";")), "")
        if m_cbr := re.match(r"^br i1 (%\S+),\s*label %([^\s,]+),\s*label %([^\s]+)$", b_term):
            cond_br_by_lbl[b_lbl] = (m_cbr.group(1), m_cbr.group(2), m_cbr.group(3))
        if any(re.match(r"^\s+%\S+\s*=\s*phi ", ln) for ln in blns):
            continue
        if m_ubr := re.match(r"^br label %([^\s]+)$", b_term):
            hdr_cand = m_ubr.group(1)
            if hdr_cand in rpo_pos and rpo_pos[b_lbl] > rpo_pos[hdr_cand]:
                latch_to_hdr[b_lbl] = hdr_cand
                latch_insts_map[b_lbl] = [
                    (bs + off, m.group(1), m.group(2))
                    for off, ln in enumerate(blns)
                    if (m := re.match(r"^\s+(%\S+)\s*=\s*(.+)$", ln))
                ]

    def _propagate_bool_fact(tok: str, val: int, out_facts: dict[str, int], depth: int = 0) -> None:
        if depth > 6 or not tok.startswith("%") or tok in out_facts:
            return
        out_facts[tok] = val
        rhs = defs.get(tok, "")
        if val == 1:
            if m_and := re.match(r"and i1 (%\S+),\s*(%\S+)$", rhs):
                _propagate_bool_fact(m_and.group(1), 1, out_facts, depth + 1)
                _propagate_bool_fact(m_and.group(2), 1, out_facts, depth + 1)
            elif m_sel := re.match(r"select i1 (%\S+),\s*i1 (%\S+),\s*i1 false$", rhs):
                _propagate_bool_fact(m_sel.group(1), 1, out_facts, depth + 1)
                _propagate_bool_fact(m_sel.group(2), 1, out_facts, depth + 1)
        elif val == 0:
            if m_or := re.match(r"or i1 (%\S+),\s*(%\S+)$", rhs):
                _propagate_bool_fact(m_or.group(1), 0, out_facts, depth + 1)
                _propagate_bool_fact(m_or.group(2), 0, out_facts, depth + 1)

    edge_known_by_lbl: dict[str, dict[str, int]] = {}
    for b_lbl, preds in preds_by_lbl.items():
        if len(preds) == 1 and preds[0] in cond_br_by_lbl:
            c_tok, t_lbl, f_lbl = cond_br_by_lbl[preds[0]]
            if t_lbl != f_lbl:
                facts: dict[str, int] = {}
                _propagate_bool_fact(c_tok, 1 if b_lbl == t_lbl else 0, facts)
                edge_known_by_lbl[b_lbl] = facts

    fold_line_repl: dict[int, str] = {}
    global_env: dict[str, int] = {}

    for lbl, s_idx, e_idx in blocks:
        bb_lines = lines[s_idx:e_idx]
        bb_txt = "\n".join(bb_lines)
        back_preds: set[str] = {lbl}
        for cand_latch, cand_hdr in latch_to_hdr.items():
            if cand_hdr == lbl and f"%{cand_latch}" in bb_txt:
                back_preds.add(cand_latch)

        phis: list[tuple[str, int, int | None, str]] = []
        insts: list[tuple[int, str, str]] = []
        term_ln = ""
        term_gidx = -1
        for off, ln in enumerate(bb_lines):
            gidx = s_idx + off
            if m := re.match(r"^\s+(%\S+)\s*=\s*phi i(\d+) (.+)$", ln):
                tok, bw, rest = m.group(1), int(m.group(2)), m.group(3)
                arms = re.findall(r"\[\s*([^,\]]+),\s*%([^\]]+)\s*\]", rest)
                back_tok = None
                init_val = None
                for vs, bname in arms:
                    vs, bname = vs.strip(), bname.strip()
                    if bname in back_preds:
                        back_tok = vs
                    elif re.fullmatch(r"-?\d+", vs):
                        init_val = int(vs) & ((1 << bw) - 1)
                    elif vs in global_env:
                        init_val = global_env[vs] & ((1 << bw) - 1)
                if back_tok is not None:
                    phis.append((tok, bw, init_val, back_tok))
            elif m := re.match(r"^\s+(%\S+)\s*=\s*(.+)$", ln):
                insts.append((gidx, m.group(1), m.group(2)))
            elif re.match(r"^\s+(?:br |switch )", ln):
                term_ln = ln.strip()
                term_gidx = gidx

        if not phis:
            if lbl in latch_to_hdr and latch_to_hdr[lbl] in block_map:
                hdr_s, hdr_e = block_map[latch_to_hdr[lbl]]
                if any(f"%{lbl}" in ln and "phi " in ln for ln in lines[hdr_s:hdr_e]):
                    continue
            # Propagate provably-concrete values through straight-line / preheader / `.fswdef` blocks
            # using lockstep dual-seed evaluation (preventing 1-bit/icmp collisions on runtime inputs).
            senv: dict[str, tuple[int, int]] = {k: (v, v) for k, v in global_env.items()}
            for ek, ev in edge_known_by_lbl.get(lbl, {}).items():
                senv[ek] = (ev, ev)
            dctr = [0]
            s1, s2 = 0x123456789ABCDEF1, 0x9E3779B97F4A7C15

            def _nd_pair(bw: int) -> tuple[int, int]:
                dctr[0] += 1
                msk = (1 << bw) - 1
                r1 = (((s1 ^ (dctr[0] * 0xBF58476D1CE4E5B9)) * 0x94D049BB133111EB) & m64) & msk
                r2 = (((s2 ^ (dctr[0] * 0xBF58476D1CE4E5B9)) * 0x94D049BB133111EB) & m64) & msk
                if r1 == r2:
                    r2 = (r2 ^ 1) & msk
                return (r1, r2)

            def _gv_pair(x: str, bw: int = 64) -> tuple[int, int] | None:
                x = x.strip()
                msk = (1 << bw) - 1
                if re.fullmatch(r"-?\d+", x):
                    c = int(x) & msk
                    return (c, c)
                if x in ("false", "poison", "undef"):
                    return (0, 0)
                if x == "true":
                    return (1, 1)
                if x in senv:
                    p = senv[x]
                    return (p[0] & msk, p[1] & msk)
                if x.startswith("%"):
                    if bw < 32:
                        return None
                    senv[x] = _nd_pair(bw)
                    return senv[x]
                return None

            for _, dst, rhs in insts:
                val_p: tuple[int, int] | None = None
                if m := re.match(
                    r"(add|sub|mul|and|or|xor|shl|lshr|ashr)(?: nuw| nsw| disjoint| exact)* i(\d+) ([^,]+), ([^,\s]+)",
                    rhs,
                ):
                    op, bw = m.group(1), int(m.group(2))
                    pa, pb = _gv_pair(m.group(3), bw), _gv_pair(m.group(4), bw)
                    if op in ("mul", "and") and (pa == (0, 0) or pb == (0, 0)):
                        val_p = (0, 0)
                    elif pa is not None and pb is not None:
                        msk = (1 << bw) - 1
                        out2 = []
                        for a, b in ((pa[0], pb[0]), (pa[1], pb[1])):
                            if op == "add":
                                out2.append((a + b) & msk)
                            elif op == "sub":
                                out2.append((a - b) & msk)
                            elif op == "mul":
                                out2.append((a * b) & msk)
                            elif op == "and":
                                out2.append(a & b)
                            elif op == "or":
                                out2.append(a | b)
                            elif op == "xor":
                                out2.append(a ^ b)
                            elif op == "shl":
                                out2.append((a << (b & (bw - 1))) & msk)
                            elif op == "lshr":
                                out2.append((a >> (b & (bw - 1))) & msk)
                            else:
                                sa = a - (1 << bw) if a >= (1 << (bw - 1)) else a
                                out2.append((sa >> (b & (bw - 1))) & msk)
                        val_p = (out2[0], out2[1])
                elif m := re.match(r"icmp (eq|ne|ugt|uge|ult|ule|sgt|sge|slt|sle) i(\d+) ([^,]+), ([^,\s]+)", rhs):
                    pred, bw = m.group(1), int(m.group(2))
                    pa, pb = _gv_pair(m.group(3), bw), _gv_pair(m.group(4), bw)
                    if pa is not None and pb is not None and pa[0] == pa[1] and pb[0] == pb[1]:
                        a, b = pa[0], pb[0]
                        if pred == "eq":
                            c = int(a == b)
                        elif pred == "ne":
                            c = int(a != b)
                        elif pred == "ugt":
                            c = int(a > b)
                        elif pred == "uge":
                            c = int(a >= b)
                        elif pred == "ult":
                            c = int(a < b)
                        elif pred == "ule":
                            c = int(a <= b)
                        else:
                            sa = a - (1 << bw) if a >= (1 << (bw - 1)) else a
                            sb = b - (1 << bw) if b >= (1 << (bw - 1)) else b
                            if pred == "sgt":
                                c = int(sa > sb)
                            elif pred == "sge":
                                c = int(sa >= sb)
                            elif pred == "slt":
                                c = int(sa < sb)
                            else:
                                c = int(sa <= sb)
                        val_p = (c, c)
                elif m := re.match(r"select i1 ([^,]+), i(\d+) ([^,]+), i\d+ ([^,\s]+)", rhs):
                    pc, bw = _gv_pair(m.group(1), 1), int(m.group(2))
                    if pc == (1, 1):
                        val_p = _gv_pair(m.group(3), bw)
                    elif pc == (0, 0):
                        val_p = _gv_pair(m.group(4), bw)
                    else:
                        pt, pf = _gv_pair(m.group(3), bw), _gv_pair(m.group(4), bw)
                        if pt is not None and pf is not None and pt[0] == pt[1] == pf[0] == pf[1]:
                            val_p = pt
                elif m := re.match(r"(zext|trunc|sext)(?: nneg| nuw| nsw)* i(\d+) ([^ ]+) to i(\d+)", rhs):
                    op, sbw, dbw = m.group(1), int(m.group(2)), int(m.group(4))
                    pa = _gv_pair(m.group(3), sbw)
                    if pa is not None and not (dbw < sbw and dbw < 32 and pa[0] != pa[1]):
                        smsk, dmsk = (1 << sbw) - 1, (1 << dbw) - 1
                        out2 = []
                        for a in pa:
                            a &= smsk
                            if op == "sext" and (a & (1 << (sbw - 1))):
                                a |= (~smsk) & dmsk
                            out2.append(a & dmsk)
                        val_p = (out2[0], out2[1])
                elif m := re.match(r"freeze \S+ (%\S+)", rhs):
                    val_p = senv.get(m.group(1))
                elif m := re.match(r"load i(\d+),", rhs):
                    lbw = int(m.group(1))
                    if lbw >= 32:
                        val_p = _nd_pair(lbw)
                if val_p is not None:
                    senv[dst] = val_p

            for gidx, dst, rhs in insts:
                vp = senv.get(dst)
                if m_c := re.match(r"^icmp (eq|ne) i64 (%\S+),\s*(-?\d+)\s*$", rhs):
                    htok = m_c.group(2)
                    hp = senv.get(htok)
                    if has_sm(htok) and hp is not None and hp[0] == hp[1] and vp is not None and vp[0] == vp[1]:
                        indent = lines[gidx][: len(lines[gidx]) - len(lines[gidx].lstrip())]
                        fold_line_repl[gidx] = f"{indent}{dst} = icmp eq i64 0, {0 if vp[0] == 1 else 1}"
                        global_env[dst] = vp[0]
                        continue
                if not rhs.startswith(("icmp ", "select i1 ")) and vp is not None and vp[0] == vp[1]:
                    if re.search(r"\bi(?:32|64)\b", rhs):
                        global_env[dst] = vp[0]
            for jidx in range(s_idx, e_idx):
                if m_ji := re.search(r"(karyo\.jump_indirect\(i64 )(%\S+)(, i64 \d+\))", lines[jidx]):
                    jtok = m_ji.group(2)
                    jp = _gv_pair(jtok, 64) if jtok in senv else None
                    if jp is not None and jp[0] == jp[1]:
                        fold_line_repl[jidx] = lines[jidx].replace(
                            f"{m_ji.group(1)}{jtok}{m_ji.group(3)}",
                            f"{m_ji.group(1)}{jp[0]}{m_ji.group(3)}",
                        )
            continue

        if not any(iv is not None for _, _, iv, _ in phis):
            continue

        sm_icmps: dict[str, tuple[int, str, str, str, bool]] = {}
        all_loop_insts = list(insts)
        for bp in back_preds:
            if bp != lbl:
                all_loop_insts.extend(latch_insts_map.get(bp, ()))
        for gidx, dst, rhs in all_loop_insts:
            if m := re.match(r"^icmp (eq|ne) i64 (%\S+),\s*(-?\d+)\s*$", rhs):
                if has_sm(m.group(2)):
                    indent = lines[gidx][: len(lines[gidx]) - len(lines[gidx].lstrip())]
                    sm_icmps[dst] = (gidx, indent, m.group(1), m.group(2), False)
            elif m := re.match(r"^icmp (eq|ne) <2 x i64> (%\S+),\s*<i64 (-?\d+),\s*i64 (-?\d+)>\s*$", rhs):
                if has_sm(m.group(2)):
                    indent = lines[gidx][: len(lines[gidx]) - len(lines[gidx].lstrip())]
                    sm_icmps[dst] = (gidx, indent, m.group(1), m.group(2), True)

        def run_sim(
            seed: int,
        ) -> tuple[
            dict[str, list[object]],
            dict[str, list[object]],
            dict[str, list[int]],
            list[object],
            dict[str, object],
            bool,
            int,
            str | None,
        ]:
            dummy_ctr = [0]
            outer_dummy: dict[tuple[str, int], int] = {}

            def next_dummy(bw: int) -> int:
                dummy_ctr[0] += 1
                v = ((seed ^ (dummy_ctr[0] * 0xBF58476D1CE4E5B9)) * 0x94D049BB133111EB) & m64
                return v & ((1 << bw) - 1)

            def gv(x: str, env: dict[str, object], bw: int = 64):
                x = x.strip()
                msk = (1 << bw) - 1
                if re.fullmatch(r"-?\d+", x):
                    return int(x) & msk
                if x in ("false", "poison", "undef"):
                    return 0
                if x == "true":
                    return 1
                if x == "zeroinitializer":
                    return (0, 0)
                if m_v := re.match(r"<i(\d+) ([^,]+), i\d+ ([^>]+)>", x):
                    vbw = int(m_v.group(1))
                    a, b = gv(m_v.group(2), env, vbw), gv(m_v.group(3), env, vbw)
                    if a is None or b is None:
                        return None
                    return (a, b)
                if x in env:
                    return env[x]
                if x in global_env:
                    return global_env[x] & msk
                if x.startswith("%"):
                    if bw < 32:
                        return None
                    key = (x, bw)
                    if key not in outer_dummy:
                        outer_dummy[key] = next_dummy(bw)
                    return outer_dummy[key]
                return None

            env: dict[str, object] = {tok: (iv if iv is not None else next_dummy(bw)) for tok, bw, iv, _ in phis}
            traces: dict[str, list[object]] = {dst: [] for dst in sm_icmps}
            htraces: dict[str, list[object]] = {dst: [] for dst in sm_icmps}
            phi_traces: dict[str, list[int]] = {
                tok: [] for tok, bw, iv, _ in phis if iv is not None and bw in (32, 64)
            }
            sw_trace: list[object] = []
            seen_states: set[tuple] = set()
            exited = False
            exit_lbl: str | None = None
            n_iters = 0

            def eval_seq(seq_insts: list[tuple[int, str, str]]) -> None:
                for _, dst, rhs in seq_insts:
                    val = None
                    if m := re.match(
                        r"(add|sub|mul|and|or|xor|shl|lshr|ashr)(?: nuw| nsw| disjoint| exact)* i(\d+) ([^,]+), ([^,\s]+)",
                        rhs,
                    ):
                        op, bw = m.group(1), int(m.group(2))
                        a, b = gv(m.group(3), env, bw), gv(m.group(4), env, bw)
                        if op in ("mul", "and") and (a == 0 or b == 0):
                            val = 0
                        elif isinstance(a, int) and isinstance(b, int):
                            msk = (1 << bw) - 1
                            if op == "add":
                                val = (a + b) & msk
                            elif op == "sub":
                                val = (a - b) & msk
                            elif op == "mul":
                                val = (a * b) & msk
                            elif op == "and":
                                val = a & b
                            elif op == "or":
                                val = a | b
                            elif op == "xor":
                                val = a ^ b
                            elif op == "shl":
                                val = (a << (b & (bw - 1))) & msk
                            elif op == "lshr":
                                val = (a >> (b & (bw - 1))) & msk
                            elif op == "ashr":
                                sa = a - (1 << bw) if a >= (1 << (bw - 1)) else a
                                val = (sa >> (b & (bw - 1))) & msk
                    elif m := re.match(
                        r"(add|sub|mul|and|or|xor|shl|lshr)(?: nuw| nsw| disjoint| exact)* <2 x i(\d+)> ([^,]+(?:, [^>]+>)?), (.+)",
                        rhs,
                    ):
                        op, bw = m.group(1), int(m.group(2))
                        a, b = gv(m.group(3), env, bw), gv(m.group(4), env, bw)
                        if isinstance(a, tuple) and isinstance(b, tuple):
                            msk = (1 << bw) - 1
                            res_l = []
                            for k in (0, 1):
                                ak, bk = a[k], b[k]
                                if op == "add":
                                    res_l.append((ak + bk) & msk)
                                elif op == "sub":
                                    res_l.append((ak - bk) & msk)
                                elif op == "mul":
                                    res_l.append((ak * bk) & msk)
                                elif op == "and":
                                    res_l.append(ak & bk)
                                elif op == "or":
                                    res_l.append(ak | bk)
                                elif op == "xor":
                                    res_l.append(ak ^ bk)
                                elif op == "shl":
                                    res_l.append((ak << (bk & (bw - 1))) & msk)
                                elif op == "lshr":
                                    res_l.append((ak >> (bk & (bw - 1))) & msk)
                            val = (res_l[0], res_l[1])
                    elif m := re.match(r"icmp (eq|ne|ugt|uge|ult|ule|sgt|sge|slt|sle) i(\d+) ([^,]+), ([^,\s]+)", rhs):
                        pred, bw = m.group(1), int(m.group(2))
                        a, b = gv(m.group(3), env, bw), gv(m.group(4), env, bw)
                        if isinstance(a, int) and isinstance(b, int):
                            if pred == "eq":
                                val = int(a == b)
                            elif pred == "ne":
                                val = int(a != b)
                            elif pred == "ugt":
                                val = int(a > b)
                            elif pred == "uge":
                                val = int(a >= b)
                            elif pred == "ult":
                                val = int(a < b)
                            elif pred == "ule":
                                val = int(a <= b)
                            else:
                                sa = a - (1 << bw) if a >= (1 << (bw - 1)) else a
                                sb = b - (1 << bw) if b >= (1 << (bw - 1)) else b
                                if pred == "sgt":
                                    val = int(sa > sb)
                                elif pred == "sge":
                                    val = int(sa >= sb)
                                elif pred == "slt":
                                    val = int(sa < sb)
                                elif pred == "sle":
                                    val = int(sa <= sb)
                    elif m := re.match(r"icmp (eq|ne) <2 x i(\d+)> ([^,]+(?:, [^>]+>)?), (.+)", rhs):
                        pred, bw = m.group(1), int(m.group(2))
                        a, b = gv(m.group(3), env, bw), gv(m.group(4), env, bw)
                        if isinstance(a, tuple) and isinstance(b, tuple):
                            val = (
                                (int(a[0] == b[0]), int(a[1] == b[1]))
                                if pred == "eq"
                                else (int(a[0] != b[0]), int(a[1] != b[1]))
                            )
                    elif m := re.match(r"select i1 ([^,]+), i(\d+) ([^,]+), i\d+ ([^,\s]+)", rhs):
                        c, bw = gv(m.group(1), env, 1), int(m.group(2))
                        if c == 1:
                            val = gv(m.group(3), env, bw)
                        elif c == 0:
                            val = gv(m.group(4), env, bw)
                    elif m := re.match(
                        r"select <2 x i1> ([^,]+(?:, [^>]+>)?), <2 x i(\d+)> ([^,]+(?:, [^>]+>)?), <2 x i\d+> (.+)",
                        rhs,
                    ):
                        c, bw = gv(m.group(1), env, 1), int(m.group(2))
                        a, b = gv(m.group(3), env, bw), gv(m.group(4), env, bw)
                        if isinstance(c, tuple) and isinstance(a, tuple) and isinstance(b, tuple):
                            val = (a[0] if c[0] else b[0], a[1] if c[1] else b[1])
                    elif m := re.match(r"(zext|trunc|sext)(?: nneg| nuw| nsw)* i(\d+) ([^ ]+) to i(\d+)", rhs):
                        op, sbw, dbw = m.group(1), int(m.group(2)), int(m.group(4))
                        a = gv(m.group(3), env, sbw)
                        if isinstance(a, int):
                            smsk, dmsk = (1 << sbw) - 1, (1 << dbw) - 1
                            a &= smsk
                            if op == "sext" and (a & (1 << (sbw - 1))):
                                a |= (~smsk) & dmsk
                            val = a & dmsk
                    elif m := re.match(
                        r"insertelement <2 x i(\d+)> (<[^>]+>|%\S+|poison), i\d+ ([^,]+), i\d+ ([01])", rhs
                    ):
                        bw, idx = int(m.group(1)), int(m.group(4))
                        v, ev = gv(m.group(2), env, bw), gv(m.group(3), env, bw)
                        if not isinstance(v, tuple):
                            v = (0, 0)
                        if isinstance(ev, int):
                            val = (ev, v[1]) if idx == 0 else (v[0], ev)
                    elif m := re.match(
                        r"shufflevector <2 x i(\d+)> (%\S+|<[^>]+>|poison), <2 x i\d+> (%\S+|<[^>]+>|poison), <2 x i32> (zeroinitializer|<i32 [^>]+>)",
                        rhs,
                    ):
                        bw = int(m.group(1))
                        v1, v2 = gv(m.group(2), env, bw), gv(m.group(3), env, bw)
                        if isinstance(v1, tuple):
                            if not isinstance(v2, tuple):
                                v2 = (0, 0)
                            comb = (v1[0], v1[1], v2[0], v2[1])
                            if m.group(4) == "zeroinitializer":
                                val = (comb[0], comb[0])
                            else:
                                idxs = [p.strip().split()[-1] for p in m.group(4).strip("<>").split(",")]
                                val = (
                                    comb[int(idxs[0])] if idxs[0].isdigit() and int(idxs[0]) < 4 else 0,
                                    comb[int(idxs[1])] if len(idxs) > 1 and idxs[1].isdigit() and int(idxs[1]) < 4 else 0,
                                )
                    elif m := re.match(r"extractelement <2 x i(\d+)> (%\S+), i\d+ ([01])", rhs):
                        v = gv(m.group(2), env, int(m.group(1)))
                        if isinstance(v, tuple):
                            val = v[int(m.group(3))]
                    elif m := re.match(r"freeze \S+ (%\S+)", rhs):
                        val = env.get(m.group(1))
                    elif m := re.match(
                        r"(?:tail )?call \{ i(\d+), i1 \} @llvm\.(uadd|usub)\.with\.overflow\.i\d+\(i\d+ ([^,]+), i\d+ ([^)]+)\)",
                        rhs,
                    ):
                        bw, op = int(m.group(1)), m.group(2)
                        a, b = gv(m.group(3), env, bw), gv(m.group(4), env, bw)
                        if isinstance(a, int) and isinstance(b, int):
                            msk = (1 << bw) - 1
                            if op == "uadd":
                                s = a + b
                                val = (s & msk, int(s > msk))
                            else:
                                val = ((a - b) & msk, int(a < b))
                    elif m := re.match(r"extractvalue \{ i\d+, i1 \} (%\S+), ([01])", rhs):
                        v = env.get(m.group(1))
                        if isinstance(v, tuple):
                            val = v[int(m.group(2))]
                    elif m := re.match(r"load i(\d+),", rhs):
                        val = next_dummy(int(m.group(1)))
                    elif m := re.match(r"(?:tail )?call i(\d+) ", rhs):
                        val = next_dummy(int(m.group(1)))

                    env[dst] = val
                    if dst in sm_icmps:
                        traces[dst].append(val)
                        htraces[dst].append(env.get(sm_icmps[dst][3]))

            for _ in range(256):
                st_key = tuple(env.get(tok) for tok, _, _, _ in phis)
                if st_key in seen_states:
                    break
                seen_states.add(st_key)
                n_iters += 1
                for ptok in phi_traces:
                    pv = env.get(ptok)
                    if isinstance(pv, int):
                        phi_traces[ptok].append(pv)

                eval_seq(insts)
                taken_lbl: str | None = None
                if m_br := re.match(r"br i1 (%\S+), label %([^,\s]+), label %([^\s]+)", term_ln):
                    cv = gv(m_br.group(1), env, 1)
                    if cv == 1:
                        taken_lbl = m_br.group(2)
                    elif cv == 0:
                        taken_lbl = m_br.group(3)
                    if taken_lbl is not None and taken_lbl not in back_preds:
                        exited = True
                        exit_lbl = taken_lbl
                elif m_sw := re.match(r"switch i64 (%\S+), label %([^\s\[]+)", term_ln):
                    sv = gv(m_sw.group(1), env, 64)
                    sw_trace.append(sv)
                    if isinstance(sv, int):
                        cases = re.findall(r"i64 (-?\d+), label %([^\s\]]+)", "\n".join(bb_lines))
                        target_lbl = m_sw.group(2)
                        for cv_s, clbl in cases:
                            if (int(cv_s) & m64) == sv:
                                target_lbl = clbl
                                break
                        taken_lbl = target_lbl
                        if target_lbl == m_sw.group(2) and target_lbl.endswith("fswdef"):
                            if n_iters >= 2:
                                exited = True
                                exit_lbl = target_lbl
                            break
                        if target_lbl not in back_preds:
                            exited = True
                            exit_lbl = target_lbl
                if exited:
                    break
                if taken_lbl is not None and taken_lbl != lbl:
                    eval_seq(latch_insts_map.get(taken_lbl, ()))
                env = {tok: env.get(btok) for tok, _, _, btok in phis}

            return traces, htraces, phi_traces, sw_trace, env, exited, n_iters, exit_lbl

        tr1, htr1, ptr1, sw1, env1, ex1, it1, elbl1 = run_sim(0x123456789ABCDEF1)
        tr2, htr2, ptr2, sw2, env2, ex2, it2, elbl2 = run_sim(0x9E3779B97F4A7C15)

        non_back_succs = [t for t in succs_by_lbl.get(lbl, ()) if t not in back_preds]
        if ex1 and ex2 and it1 == it2 and elbl1 == elbl2 and len(set(non_back_succs)) <= 1:
            for k, v1 in env1.items():
                if isinstance(v1, int) and env2.get(k) == v1:
                    # Only export 32/64-bit arithmetic values (never 1-bit booleans)
                    krhs = defs.get(k, "")
                    if not krhs.startswith(("icmp ", "select i1 ")) and re.search(r"\bi(?:32|64)\b", krhs):
                        global_env[k] = v1

        if not ex1 or not ex2 or it1 != it2 or it1 == 0:
            continue

        # If this concrete loop exits into an `.fswdef` block with a provably-concrete
        # jump_indirect target, substitute the exact constant so zero chaff targets are harvested.
        if elbl1 and elbl1 == elbl2 and elbl1.endswith("fswdef") and elbl1 in block_map:
            es, ee = block_map[elbl1]
            for jidx in range(es, ee):
                m_ji = re.search(r"(karyo\.jump_indirect\(i64 )(%\S+)(, i64 \d+\))", lines[jidx])
                if m_ji:
                    jtok = m_ji.group(2)
                    jv1 = env1.get(jtok)
                    if isinstance(jv1, int) and env2.get(jtok) == jv1:
                        fold_line_repl[jidx] = lines[jidx].replace(
                            f"{m_ji.group(1)}{jtok}{m_ji.group(3)}",
                            f"{m_ji.group(1)}{jv1}{m_ji.group(3)}",
                        )

        # Clamp provably-covered `switch` terminators so dead `.fswdef` blocks vanish
        if (
            term_gidx >= 0
            and sw1
            and sw1 == sw2
            and all(isinstance(v, int) for v in sw1)
            and (m_sw := re.match(r"^(\s*)switch i64 (%\S+), label %([^\s\[]+)(.*)$", lines[term_gidx]))
        ):
            cases = re.findall(r"i64 (-?\d+), label %([^\s\]]+)", "\n".join(bb_lines))
            case_vals = {int(cv_s) & m64 for cv_s, _ in cases}
            if all(v in case_vals for v in sw1):
                uniq_vals = list(dict.fromkeys(sw1))
                sw_indent, sw_reg, sw_def, sw_rest = m_sw.group(1), m_sw.group(2), m_sw.group(3), m_sw.group(4)
                if len(uniq_vals) == 1:
                    fold_line_repl[term_gidx] = f"{sw_indent}switch i64 {uniq_vals[0]}, label %{sw_def}{sw_rest}"
                else:
                    pfx = f"%__karyo_swclamp_{term_gidx}"
                    clamp_lines = []
                    cur = str(uniq_vals[-1])
                    for ci, cv in enumerate(uniq_vals[:-1]):
                        cmp_r = f"{pfx}_c{ci}"
                        sel_r = f"{pfx}_s{ci}"
                        clamp_lines.append(f"{sw_indent}{cmp_r} = icmp eq i64 {sw_reg}, {cv}")
                        clamp_lines.append(f"{sw_indent}{sel_r} = select i1 {cmp_r}, i64 {cv}, i64 {cur}")
                        cur = sel_r
                    clamp_lines.append(f"{sw_indent}switch i64 {cur}, label %{sw_def}{sw_rest}")
                    fold_line_repl[term_gidx] = "\n".join(clamp_lines)

        phi_bw_map = {tok: bw for tok, bw, iv, _ in phis if iv is not None and bw in (32, 64)}
        for dst, (gidx, indent, pred, htok, is_vec) in sm_icmps.items():
            t1, t2 = tr1[dst], tr2[dst]
            h1, h2 = htr1[dst], htr2[dst]
            # Require 64-bit hash trace agreement across both independent dummy seeds!
            if not t1 or t1 != t2 or not h1 or h1 != h2 or any(v is None for v in h1):
                continue
            match_iters: list[int] = []
            for k_idx, val in enumerate(t1):
                if not is_vec:
                    if (pred == "eq" and val == 1) or (pred == "ne" and val == 0):
                        match_iters.append(k_idx)
                else:
                    if (pred == "eq" and (val[0] == 1 or val[1] == 1)) or (
                        pred == "ne" and (val[0] == 0 or val[1] == 0)
                    ):
                        match_iters.append(k_idx)
            if not match_iters:
                if not is_vec:
                    fold_line_repl[gidx] = f"{indent}{dst} = icmp {pred} i64 0, 1"
                else:
                    fold_line_repl[gidx] = f"{indent}{dst} = icmp {pred} <2 x i64> zeroinitializer, <i64 1, i64 1>"
            elif not is_vec and len(match_iters) == 1 and it1 >= 2:
                # Multi-PHI SplitMix64 loop-exit bound simplification: replace 25-op SplitMix64
                # check with a single `icmp eq/ne i<bw> %ind_phi, <exit_val>`!
                mk = match_iters[0]
                for ptok, pbw in phi_bw_map.items():
                    pt1, pt2 = ptr1.get(ptok, []), ptr2.get(ptok, [])
                    if len(pt1) == it1 and pt1 == pt2:
                        target_pv = pt1[mk]
                        if pt1.count(target_pv) == 1:
                            spv = target_pv - (1 << pbw) if target_pv >= (1 << (pbw - 1)) else target_pv
                            fold_line_repl[gidx] = f"{indent}{dst} = icmp {pred} i{pbw} {ptok}, {spv}"
                            break

    if not fold_line_repl:
        return ir_text
    out = [fold_line_repl.get(i, ln) for i, ln in enumerate(lines)]
    return "\n".join(out) + "\n"


def simplify_bitsliced_cones_z3(ir_text: str, timeout_ms: int = 500) -> str:
    """Recombine EAC's multi-slice carry/borrow arithmetic & MBA trees (`x + K`, `x ^ K`,
    `x + y`, `x - y`, `x ^ y`, `(A + B) - 2*(A & B)`) via 8-vector concrete fingerprinting
    followed by a formal Z3 `QF_BV` equivalence proof on each matched cone."""
    try:
        import z3
    except ImportError:
        return ir_text

    lines = ir_text.splitlines()
    blocks: list[tuple[str, int, int]] = []
    cur_lbl = None
    cur_s = 0
    for idx, ln in enumerate(lines):
        if m := re.match(r"^([A-Za-z0-9_.\-]+):(?:\s*;.*)?$", ln):
            if cur_lbl is not None:
                blocks.append((cur_lbl, cur_s, idx))
            cur_lbl = m.group(1)
            cur_s = idx + 1
        elif ln.startswith("}") and cur_lbl is not None:
            blocks.append((cur_lbl, cur_s, idx))
            cur_lbl = None

    seeds = [
        0x0123456789ABCDEF,
        0xFEDCBA9876543210,
        0x00003FFFFFFFFFFF,
        0x00000000007FFFFF,
        0xFFFFFFFFFF800010,
        0x00000000003FFFFE,
        0x7FFFFFFFFFFFFFFF,
        0x9E3779B97F4A7C15,
    ]
    n_vec = len(seeds)
    repl_lines: dict[int, str] = {}

    bin_re = re.compile(
        r"^(add|sub|mul|and|or|xor|shl|lshr|ashr)(?: nuw| nsw| disjoint| exact)* i(\d+) ([^,]+),\s*([^,\s]+)$"
    )
    cmp_re = re.compile(r"^icmp (eq|ne|ugt|uge|ult|ule|sgt|sge|slt|sle) i(\d+) ([^,]+),\s*([^,\s]+)$")
    cast_re = re.compile(r"^(zext|trunc|sext)(?: nneg| nuw| nsw)* i(\d+) ([^ ]+) to i(\d+)$")
    sel_re = re.compile(r"^select i1 ([^,]+),\s*i(\d+) ([^,]+),\s*i\d+ ([^,\s]+)$")

    for _, bs, be in blocks:
        insts: list[tuple[int, str, str, str]] = []
        inst_by_dst: dict[str, tuple[int, str]] = {}
        for lidx in range(bs, be):
            ln = lines[lidx]
            if m := re.match(r"^(\s+)(%\S+)\s*=\s*(.+)$", ln):
                indent, dst, rhs = m.groups()
                if not rhs.startswith("phi "):
                    insts.append((lidx, indent, dst, rhs))
                    inst_by_dst[dst] = (lidx, rhs)

        if len(insts) < 6:
            continue

        vecs: dict[str, tuple[int, ...]] = {}
        widths: dict[str, int] = {}
        ext_counter = 0

        def get_vec(tok: str, bw: int) -> tuple[int, ...]:
            nonlocal ext_counter
            tok = tok.strip()
            msk = (1 << bw) - 1
            if re.fullmatch(r"-?\d+", tok):
                c = int(tok) & msk
                return (c,) * n_vec
            if tok in ("false", "poison", "undef"):
                return (0,) * n_vec
            if tok == "true":
                return (1,) * n_vec
            if tok in vecs:
                return tuple(v & msk for v in vecs[tok])
            ext_counter += 1
            k = ext_counter
            out = []
            for r, s in enumerate(seeds):
                h = (
                    (s ^ (k * 0xBF58476D1CE4E5B9 + r * 0x94D049BB133111EB)) * 0xD6E8FEB86659FD93
                ) & 0xFFFFFFFFFFFFFFFF
                if r == 2 and k <= 4:
                    h = (0x7FFFFF if k % 2 else 0x1FFF) ^ (k * 3)
                elif r == 3 and k <= 4:
                    h = 0x3FFFFF if k % 2 else 0xFFFFFFFFFFFFE001
                out.append(h & msk)
            t = tuple(out)
            vecs[tok] = t
            widths[tok] = bw
            return t

        pure_ops: set[str] = set()
        for _, _, dst, rhs in insts:
            if m := bin_re.match(rhs):
                op, bw, a_s, b_s = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                if bw not in (1, 8, 16, 32, 64):
                    continue
                av, bv = get_vec(a_s, bw), get_vec(b_s, bw)
                msk = (1 << bw) - 1
                res = []
                for a, b in zip(av, bv):
                    if op == "add":
                        res.append((a + b) & msk)
                    elif op == "sub":
                        res.append((a - b) & msk)
                    elif op == "mul":
                        res.append((a * b) & msk)
                    elif op == "and":
                        res.append(a & b)
                    elif op == "or":
                        res.append(a | b)
                    elif op == "xor":
                        res.append(a ^ b)
                    elif op == "shl":
                        res.append((a << (b & (bw - 1))) & msk)
                    elif op == "lshr":
                        res.append((a >> (b & (bw - 1))) & msk)
                    else:
                        sa = a - (1 << bw) if a >= (1 << (bw - 1)) else a
                        res.append((sa >> (b & (bw - 1))) & msk)
                vecs[dst] = tuple(res)
                widths[dst] = bw
                pure_ops.add(dst)
            elif m := cmp_re.match(rhs):
                pred, bw, a_s, b_s = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                if bw not in (1, 8, 16, 32, 64):
                    continue
                av, bv = get_vec(a_s, bw), get_vec(b_s, bw)
                res = []
                for a, b in zip(av, bv):
                    if pred == "eq":
                        res.append(int(a == b))
                    elif pred == "ne":
                        res.append(int(a != b))
                    elif pred == "ugt":
                        res.append(int(a > b))
                    elif pred == "uge":
                        res.append(int(a >= b))
                    elif pred == "ult":
                        res.append(int(a < b))
                    elif pred == "ule":
                        res.append(int(a <= b))
                    else:
                        sa = a - (1 << bw) if a >= (1 << (bw - 1)) else a
                        sb = b - (1 << bw) if b >= (1 << (bw - 1)) else b
                        if pred == "sgt":
                            res.append(int(sa > sb))
                        elif pred == "sge":
                            res.append(int(sa >= sb))
                        elif pred == "slt":
                            res.append(int(sa < sb))
                        else:
                            res.append(int(sa <= sb))
                vecs[dst] = tuple(res)
                widths[dst] = 1
                pure_ops.add(dst)
            elif m := cast_re.match(rhs):
                op, sbw, a_s, dbw = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
                if sbw not in (1, 8, 16, 32, 64) or dbw not in (1, 8, 16, 32, 64):
                    continue
                av = get_vec(a_s, sbw)
                smsk, dmsk = (1 << sbw) - 1, (1 << dbw) - 1
                res = []
                for a in av:
                    v = a & smsk
                    if op == "sext" and (v & (1 << (sbw - 1))):
                        v |= (~smsk) & dmsk
                    res.append(v & dmsk)
                vecs[dst] = tuple(res)
                widths[dst] = dbw
                pure_ops.add(dst)
            elif m := sel_re.match(rhs):
                c_s, bw, t_s, f_s = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                if bw not in (1, 8, 16, 32, 64):
                    continue
                cv, tv, fv = get_vec(c_s, 1), get_vec(t_s, bw), get_vec(f_s, bw)
                vecs[dst] = tuple(t if c else f for c, t, f in zip(cv, tv, fv))
                widths[dst] = bw
                pure_ops.add(dst)

        def collect_cone(root: str, stop_at_mul: bool = False) -> tuple[list[str], list[str]]:
            order: list[str] = []
            visited: set[str] = set()
            ext_vars: list[str] = []

            def dfs(t: str) -> None:
                if not t.startswith("%") or t in visited:
                    return
                visited.add(t)
                if t in pure_ops and t in inst_by_dst:
                    _, r = inst_by_dst[t]
                    if stop_at_mul and t != root and r.startswith("mul "):
                        ext_vars.append(t)
                        return
                    for sub in re.findall(r"%[^\s,>)\]]+", r):
                        if sub != t:
                            dfs(sub)
                    order.append(t)
                else:
                    ext_vars.append(t)

            dfs(root)
            return order, ext_vars

        def verify_z3(
            cone_order: list[str], root: str, cand_kind: str, x_tok: str, y_or_k: str | int, bw: int
        ) -> bool:
            zenv: dict[str, z3.BitVecRef] = {}
            var_id = 0

            def zv(tok: str, w: int) -> z3.BitVecRef:
                nonlocal var_id
                tok = tok.strip()
                if re.fullmatch(r"-?\d+", tok):
                    return z3.BitVecVal(int(tok) & ((1 << w) - 1), w)
                if tok in ("false", "poison", "undef"):
                    return z3.BitVecVal(0, w)
                if tok == "true":
                    return z3.BitVecVal(1, w)
                if tok in zenv:
                    cur = zenv[tok]
                    cw = cur.size()
                    if cw == w:
                        return cur
                    return z3.ZeroExt(w - cw, cur) if cw < w else z3.Extract(w - 1, 0, cur)
                var_id += 1
                bv = z3.BitVec(f"v_{var_id}", widths.get(tok, w))
                zenv[tok] = bv
                if bv.size() == w:
                    return bv
                return z3.ZeroExt(w - bv.size(), bv) if bv.size() < w else z3.Extract(w - 1, 0, bv)

            for t in cone_order:
                _, rhs = inst_by_dst[t]
                if m := bin_re.match(rhs):
                    op, w, a_s, b_s = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                    a, b = zv(a_s, w), zv(b_s, w)
                    if op == "add":
                        zenv[t] = a + b
                    elif op == "sub":
                        zenv[t] = a - b
                    elif op == "mul":
                        zenv[t] = a * b
                    elif op == "and":
                        zenv[t] = a & b
                    elif op == "or":
                        zenv[t] = a | b
                    elif op == "xor":
                        zenv[t] = a ^ b
                    elif op == "shl":
                        zenv[t] = a << (b & z3.BitVecVal(w - 1, w))
                    elif op == "lshr":
                        zenv[t] = z3.LShR(a, b & z3.BitVecVal(w - 1, w))
                    else:
                        zenv[t] = a >> (b & z3.BitVecVal(w - 1, w))
                elif m := cmp_re.match(rhs):
                    pred, w, a_s, b_s = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                    a, b = zv(a_s, w), zv(b_s, w)
                    if pred == "eq":
                        c = a == b
                    elif pred == "ne":
                        c = a != b
                    elif pred == "ugt":
                        c = z3.UGT(a, b)
                    elif pred == "uge":
                        c = z3.UGE(a, b)
                    elif pred == "ult":
                        c = z3.ULT(a, b)
                    elif pred == "ule":
                        c = z3.ULE(a, b)
                    elif pred == "sgt":
                        c = a > b
                    elif pred == "sge":
                        c = a >= b
                    elif pred == "slt":
                        c = a < b
                    else:
                        c = a <= b
                    zenv[t] = z3.If(c, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
                elif m := cast_re.match(rhs):
                    op, sw, a_s, dw = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
                    a = zv(a_s, sw)
                    if dw == sw:
                        zenv[t] = a
                    elif dw < sw:
                        zenv[t] = z3.Extract(dw - 1, 0, a)
                    elif op == "sext":
                        zenv[t] = z3.SignExt(dw - sw, a)
                    else:
                        zenv[t] = z3.ZeroExt(dw - sw, a)
                elif m := sel_re.match(rhs):
                    c_s, w, t_s, f_s = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                    c, tv, fv = zv(c_s, 1), zv(t_s, w), zv(f_s, w)
                    zenv[t] = z3.If(c == z3.BitVecVal(1, 1), tv, fv)

            z_out = zenv[root]
            zx = zv(x_tok, bw)
            if cand_kind == "add_const":
                z_cand = zx + z3.BitVecVal(int(y_or_k), bw)
            elif cand_kind == "xor_const":
                z_cand = zx ^ z3.BitVecVal(int(y_or_k), bw)
            elif cand_kind == "add":
                z_cand = zx + zv(str(y_or_k), bw)
            elif cand_kind == "sub":
                z_cand = zx - zv(str(y_or_k), bw)
            elif cand_kind == "xor":
                z_cand = zx ^ zv(str(y_or_k), bw)
            else:
                return False

            s = z3.Solver()
            s.set("timeout", timeout_ms)
            s.add(z_out != z_cand)
            return s.check() == z3.unsat

        def prove_equiv(
            root: str, full_cone: list[str], cand_kind: str, x_tok: str, y_or_k: str | int, bw: int
        ) -> bool:
            fast_cone, _ = collect_cone(root, stop_at_mul=True)
            if verify_z3(fast_cone, root, cand_kind, x_tok, y_or_k, bw):
                return True
            if len(fast_cone) != len(full_cone):
                return verify_z3(full_cone, root, cand_kind, x_tok, y_or_k, bw)
            return False

        replaced_cone_nodes: set[str] = set()
        for lidx, indent, dst, rhs in reversed(insts):
            if dst not in pure_ops or dst in replaced_cone_nodes:
                continue
            bw = widths.get(dst, 0)
            if bw not in (32, 64) or not rhs.startswith(("or ", "add ", "sub ", "xor ")):
                continue
            direct_ops = set(re.findall(r"%[^\s,>)\]]+", rhs))
            cone, ext_vars = collect_cone(dst)
            if len(cone) < 8 or len(cone) > 120:
                continue
            has_cmp = any(inst_by_dst[c][1].startswith("icmp ") for c in cone)
            has_shf = any(inst_by_dst[c][1].startswith(("lshr ", "shl ")) for c in cone)
            if not (has_cmp and has_shf):
                continue

            out_v = vecs[dst]
            msk = (1 << bw) - 1
            cands = [t for t in ext_vars + cone[:-1] if widths.get(t) == bw and t not in direct_ops]
            seen_c: set[str] = set()
            uniq_cands = [t for t in cands if not (t in seen_c or seen_c.add(t))]

            matched_ir: str | None = None
            for x in uniq_cands:
                if vecs[x] == out_v:
                    if prove_equiv(dst, cone, "add_const", x, 0, bw):
                        matched_ir = f"{indent}{dst} = add i{bw} {x}, 0"
                        break

            if matched_ir is None:
                for x in uniq_cands:
                    xv = vecs[x]
                    d0 = (out_v[0] - xv[0]) & msk
                    if all(((out_v[r] - xv[r]) & msk) == d0 for r in range(1, n_vec)):
                        if prove_equiv(dst, cone, "add_const", x, d0, bw):
                            sd = d0 - (1 << bw) if d0 >= (1 << (bw - 1)) else d0
                            matched_ir = f"{indent}{dst} = add i{bw} {x}, {sd}"
                            break
                    x0 = out_v[0] ^ xv[0]
                    if all((out_v[r] ^ xv[r]) == x0 for r in range(1, n_vec)):
                        if prove_equiv(dst, cone, "xor_const", x, x0, bw):
                            sx = x0 - (1 << bw) if x0 >= (1 << (bw - 1)) else x0
                            matched_ir = f"{indent}{dst} = xor i{bw} {x}, {sx}"
                            break

            if matched_ir is None and len(uniq_cands) <= 64:
                by_vec = {vecs[t]: t for t in reversed(uniq_cands)}
                for x in uniq_cands:
                    xv = vecs[x]
                    need_add = tuple((out_v[r] - xv[r]) & msk for r in range(n_vec))
                    if (y := by_vec.get(need_add)) and y != dst and not ({x, y} <= direct_ops):
                        if prove_equiv(dst, cone, "add", x, y, bw):
                            matched_ir = f"{indent}{dst} = add i{bw} {x}, {y}"
                            break
                    need_xor = tuple(out_v[r] ^ xv[r] for r in range(n_vec))
                    if (y := by_vec.get(need_xor)) and y != dst and not ({x, y} <= direct_ops):
                        if prove_equiv(dst, cone, "xor", x, y, bw):
                            matched_ir = f"{indent}{dst} = xor i{bw} {x}, {y}"
                            break
                    need_sub = tuple((xv[r] - out_v[r]) & msk for r in range(n_vec))
                    if (y := by_vec.get(need_sub)) and y != dst and not ({x, y} <= direct_ops):
                        if prove_equiv(dst, cone, "sub", x, y, bw):
                            matched_ir = f"{indent}{dst} = sub i{bw} {x}, {y}"
                            break

            if matched_ir is not None:
                repl_lines[lidx] = matched_ir
                replaced_cone_nodes.update(cone[:-1])

    if not repl_lines:
        return ir_text
    out_lines = [repl_lines.get(i, ln) for i, ln in enumerate(lines)]
    return "\n".join(out_lines) + "\n"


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
    parser.add_argument(
        "--resolve-rounds",
        type=int,
        default=32,
        help="Iterative Python target-harvesting rounds via force_succ (default: 32)",
    )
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

    def custom_key_fn(state, next_addr: int, h: int) -> int:
        r12 = state.reg("r12")
        if r12 is not None:
            h = ((h ^ r12) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
            for off in (0x198, 0x199, 0x1A0):
                v = state.mem(r12 + off, 8)
                if v is not None and (text_lo <= v < vm_hi):
                    h = ((h ^ v) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        for rname in ("rbp", "rbx"):
            rv = state.reg(rname)
            if rv is not None and (text_lo <= rv < vm_hi):
                h = ((h ^ rv) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        if (0x14038339F <= next_addr < 0x1403833FA) or (0x140383BA1 <= next_addr < 0x140383BFC):
            for rname in ("rcx", "rdi", "rdx"):
                rv = state.reg(rname)
                if rv is not None:
                    h = ((h ^ (rv + 1)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return h

    force_succ: dict[int, list[int]] = {}
    res: karyo.ConcolicResult | None = None

    with proj.experiment("devirt_eac_driver_entry") as exp:
        max_rounds = max(1, args.resolve_rounds)
        final_optimized = False
        scalar_opt = (
            "function(scalarizer,sroa,early-cse,sccp,gvn,correlated-propagation,"
            "jump-threading,instcombine<no-verify-fixpoint>,dse,adce,simplifycfg)"
        )
        for rnd in range(max_rounds):
            is_last_budget = rnd + 1 >= max_rounds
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
                    force_succ=dict(force_succ),
                ),
                max_nodes=350000,
                max_node_revisits=8,
                optimize=True,
            )

            t_exp = time.perf_counter()
            res = proj.explore_concolic(cfg, resume_from=res, resume_ir=None)
            final_optimized = True

            # Unpack SLP `<2/4/8 x i64>` bundles first so every SplitMix64 check is scalar,
            # then fold runtime-tainted opaque predicates, finite/inductive phi SplitMix64 checks,
            # and concrete loop chaff without re-running SLPVectorizer.
            res.ir.run_passes("function(scalarizer,instcombine<no-verify-fixpoint>,early-cse,dce)")
            res.ir.run_passes("cleanup_split_phis,partial_reg_cleanup,mba_simplify")
            # Stage 0: fold straight-line (non-PHI) SplitMix64 opaque predicates first so dead
            # `select` arms are pruned before propagating taint across diamond PHIs.
            res.ir.apply_pass(lambda txt: fold_eac_hash_predicates(txt, proj.image_base, vm_hi, False, False))
            res.ir.run_passes(scalar_opt)
            # Stage 1: fold multi-hop acyclic (diamond-PHI) SplitMix64 opaque predicates to fixpoint.
            for _ in range(3):
                prev_ir = res.ir.text
                res.ir.apply_pass(lambda txt: fold_eac_hash_predicates(txt, proj.image_base, vm_hi, False, True))
                if res.ir.text == prev_ir:
                    break
                res.ir.run_passes(scalar_opt)
            res.ir.run_passes("cleanup_split_phis,partial_reg_cleanup")
            # Stage 2: evaluate untainted finite-join & inductive loop SplitMix64 PHIs.
            res.ir.apply_pass(lambda txt: fold_eac_hash_predicates(txt, proj.image_base, vm_hi, True, True))
            res.ir.run_passes(scalar_opt)
            for _ in range(3):
                prev_ir = res.ir.text
                res.ir.apply_pass(fold_concrete_loop_chaff)
                res.ir.apply_pass(prune_covered_switches)
                if res.ir.text == prev_ir:
                    break
                res.ir.run_passes(scalar_opt)
            res.ir.apply_pass(lambda txt: canonicalize_extern_subcalls(txt, is_external_sub))
            ok, err = res.ir.verify()
            if not ok:
                print(f"Error: LLVM IR verification failed: {err}", file=sys.stderr)
                sys.exit(1)

            ir_lines = res.ir.text.splitlines()
            rem_ji = sum(1 for ln in ir_lines if "karyo.jump_indirect(" in ln and "declare" not in ln)
            print(
                f"[round {rnd}] {time.perf_counter() - t_exp:.2f}s: "
                f"nodes={res.nodes_emitted}, vstates={res.unique_vstates}, "
                f"ext_calls={res.external_calls}, vm_exits={res.vm_exits}, "
                f"ir_lines={len(ir_lines)}, remaining_jump_indirect={rem_ji}"
            )
            if args.dump_ir:
                args.dump_ir.parent.mkdir(parents=True, exist_ok=True)
                args.dump_ir.write_text(res.ir.text)

            if res.vm_exits > 0 and rem_ji == 0:
                break
            if rem_ji == 0 or is_last_budget:
                break

            def _merge_harvested(hv: dict[int, list[tuple[int, bool]]]) -> int:
                n_added = 0
                for from_va, tgts in hv.items():
                    all_vas = [va for va, _ in tgts]
                    ret_vas = [va for va, is_ret in tgts if is_ret]
                    if ret_vas:
                        print(f"    [!] Discovered VMEXIT ret stub(s) from {from_va:#x}: {[hex(v) for v in ret_vas]}")
                    prev = force_succ.get(from_va, [])
                    merged = sorted(set(prev) | set(all_vas))
                    if merged != prev:
                        force_succ[from_va] = merged
                        n_added += 1
                        print(f"    [+] {from_va:#x} -> {[hex(v) for v in merged]}")
                return n_added

            harvested = extract_eac_jump_targets(proj, res.ir.text, text_lo, vm_hi, proj.image_base)
            added = _merge_harvested(harvested)
            if added == 0:
                res.ir.run_passes("default<O3>,function(scalarizer,instcombine<no-verify-fixpoint>,early-cse,dce,simplifycfg)")
                added = _merge_harvested(extract_eac_jump_targets(proj, res.ir.text, text_lo, vm_hi, proj.image_base))
            print(f"    Harvested {added} EAC multi-way jump site(s) for next round.")
            if added == 0:
                for ln in res.ir.text.splitlines():
                    if "karyo.jump_indirect(" in ln and "declare" not in ln:
                        print(f"    [unharvested] {ln.strip()}")
                break

        # Final full 3-round arena/stack optimization + SplitMix64 cleanup once CFG has converged
        if not final_optimized and max_rounds > 1:
            t_fin = time.perf_counter()
            cfg_fin = karyo.ConcolicConfig(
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
                    force_succ=dict(force_succ),
                ),
                max_nodes=350000,
                max_node_revisits=8,
                optimize=True,
            )
            res = proj.explore_concolic(cfg_fin)
            res.ir.apply_pass(lambda txt: fold_eac_hash_predicates(txt, proj.image_base, vm_hi, False))
            res.ir.run_passes("default<O1>,gvn,sccp,simplifycfg")
            res.ir.apply_pass(lambda txt: fold_eac_hash_predicates(txt, proj.image_base, vm_hi, True))
            res.ir.run_passes("default<O2>")
            for _ in range(3):
                prev_ir = res.ir.text
                res.ir.apply_pass(fold_concrete_loop_chaff)
                if res.ir.text == prev_ir:
                    break
                res.ir.run_passes("default<O2>")
            print(f"[final] {time.perf_counter() - t_fin:.2f}s: full optimization complete (vm_exits={res.vm_exits})")
        res.ir.run_passes("default<O3>,function(scalarizer,instcombine<no-verify-fixpoint>,early-cse,dce,simplifycfg)")
        res.ir.run_passes("cleanup_split_phis,partial_reg_cleanup,mba_simplify,cobra_mba")
        res.ir.apply_pass(prune_covered_switches)
        res.ir.run_passes("function(simplifycfg,adce,dce)")
        res.ir.apply_pass(lambda txt: canonicalize_extern_subcalls(txt, is_external_sub))
        for _ in range(2):
            prev_ir = res.ir.text
            res.ir.apply_pass(simplify_bitsliced_cones_z3)
            if res.ir.text == prev_ir:
                break
            res.ir.run_passes("function(instcombine<no-verify-fixpoint>,early-cse,gvn,dse,adce,simplifycfg)")
        exp.commit("eac_driver_entry_ok")

    assert res is not None
    ir_text = res.ir.text
    ir_lines = ir_text.splitlines()
    calls = sorted({ln.split("@")[1].split("(")[0] for ln in ir_lines if "call i64 @sub_" in ln})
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
