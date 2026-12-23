#!/usr/bin/env python3
"""Second-pass dynamic API resolver & call-site rewriter for devirtualized VM C drivers.

Built using ONLY Karyo's Python API (`import karyo`):
  1. Opens a devirtualized PE32+ driver (e.g. `devirt.sys`) in a Karyo workspace.
  2. Scans `.text` via `proj.disasm_range()` for `lea rcx, [utf16_api_name]; call <resolver>;
     mov [global_slot], rax` sequences to recover `global_va -> ApiName`.
  3. Discovers all thin wrapper functions (e.g. `sub_14000D1C0`, `sub_14000D1D8`, ...)
     called from `.text` or `.karyo` that dispatch through those global slots.
  4. Calls `proj.patch_binary(..., add_imports=..., import_rewrites=...)` to non-destructively
     extend the PE32+ Import Directory (preserving all existing `.rdata` IAT slots), emit
     `jmp [__imp_<Api>]` thunks, rewrite every `call/jmp wrapper` across `.text` and `.karyo`,
     and patch each wrapper entry to `jmp [__imp_<Api>]`.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "build" / "python", REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import karyo


def read_utf16le_ident(proj: karyo.Project, va: int) -> str | None:
    raw = proj.overlay.read(va, 128)
    if not raw or len(raw) < 6:
        return None
    s = raw.decode("utf-16le", errors="ignore").split("\x00")[0]
    if not (3 <= len(s) <= 64 and (s[0].isalpha() or s[0] == "_") and all(c.isalnum() or c == "_" for c in s)):
        return None
    return s


def recover_resolved_api_globals(
    proj: karyo.Project, text_lo: int, text_hi: int, resolver_va: int | None = None
) -> tuple[int, dict[int, str]]:
    """Recover `{global_va: api_name}` by scanning `.text` for
    `lea rcx, [utf16_str]; call <resolver>; mov [global], rax` sequences."""
    candidates: list[tuple[int, int, str]] = []
    for p in proj.pdata_entries:
        if not (text_lo <= p.start_va < text_hi):
            continue
        last_lea_rcx: int | None = None
        last_call: int | None = None
        for ins in proj.disasm_range(p.start_va, p.end_va):
            m, ops = ins["mnemonic"], ins["operands"]
            if (
                m == "lea"
                and len(ops) == 2
                and ops[0].get("reg") == "rcx"
                and ops[1].get("type") == "mem"
                and ops[1].get("base_reg") == "rip"
            ):
                last_lea_rcx = ins["va"] + ins["length"] + ops[1]["disp"]
            elif m == "call" and ins["direct_target"] is not None:
                last_call = ins["direct_target"]
            elif (
                m == "mov"
                and len(ops) == 2
                and ops[0].get("type") == "mem"
                and ops[0].get("base_reg") == "rip"
                and ops[1].get("reg") == "rax"
            ):
                if last_lea_rcx is not None and last_call is not None:
                    if resolver_va is None or last_call == resolver_va:
                        name = read_utf16le_ident(proj, last_lea_rcx)
                        if name:
                            glob_va = ins["va"] + ins["length"] + ops[0]["disp"]
                            candidates.append((last_call, glob_va, name))
                    last_lea_rcx = None

    if not candidates:
        return 0, {}
    if resolver_va is None:
        resolver_va = Counter(c[0] for c in candidates).most_common(1)[0][0]
    return resolver_va, {g: name for callee, g, name in candidates if callee == resolver_va}


def discover_wrappers_and_callers(
    proj: karyo.Project,
    resolved: dict[int, str],
    text_lo: int,
    text_hi: int,
    karyo_lo: int | None,
    karyo_hi: int | None,
) -> tuple[dict[int, str], dict[int, list[int]]]:
    """Find all thin API wrappers in `.text` and all direct `call`/`jmp` sites in `.text` + `.karyo`."""
    call_sites: dict[int, list[int]] = {}

    for p in proj.pdata_entries:
        if not (text_lo <= p.start_va < text_hi):
            continue
        for ins in proj.disasm_range(p.start_va, p.end_va):
            if ins["mnemonic"] in ("call", "jmp") and ins["direct_target"] is not None:
                tgt = ins["direct_target"]
                if text_lo <= tgt < text_hi:
                    call_sites.setdefault(tgt, []).append(ins["va"])

    if karyo_lo is not None and karyo_hi is not None:
        karyo_funcs = sorted({
            insns[0]["direct_target"]
            for p in proj.pdata_entries
            for insns in [proj.disasm(p.start_va, max_insns=2)]
            if insns and insns[0]["mnemonic"] == "jmp" and insns[0]["direct_target"] is not None
            and karyo_lo <= insns[0]["direct_target"] < karyo_hi
        })
        for idx, start in enumerate(karyo_funcs):
            end = karyo_funcs[idx + 1] if idx + 1 < len(karyo_funcs) else karyo_hi
            for ins in proj.disasm_range(start, end):
                if ins["mnemonic"] in ("call", "jmp") and ins["direct_target"] is not None:
                    tgt = ins["direct_target"]
                    if text_lo <= tgt < text_hi:
                        call_sites.setdefault(tgt, []).append(ins["va"])

    wrappers: dict[int, str] = {}
    for tgt in sorted(call_sites):
        body: list[dict] = []
        for ins in proj.disasm(tgt, max_insns=24):
            if ins["mnemonic"] == "int3":
                break
            body.append(ins)
            if ins["mnemonic"] == "ret":
                break
        if len(body) > 22:
            continue

        reg_loads: dict[str, int] = {}
        direct_calls = 0
        matched_glob: int | None = None
        for ins in body:
            m, ops = ins["mnemonic"], ins["operands"]
            if m == "call" and ins["direct_target"] is not None:
                direct_calls += 1
            elif (
                m == "mov"
                and len(ops) == 2
                and ops[0].get("type") == "reg"
                and ops[1].get("type") == "mem"
                and ops[1].get("base_reg") == "rip"
            ):
                g = ins["va"] + ins["length"] + ops[1]["disp"]
                if g in resolved:
                    reg_loads[ops[0]["reg"]] = g
            elif m in ("jmp", "call") and len(ops) == 1:
                op0 = ops[0]
                if op0.get("type") == "mem" and op0.get("base_reg") == "rip":
                    g = ins["va"] + ins["length"] + op0["disp"]
                    if g in resolved:
                        matched_glob = g
                elif op0.get("type") == "reg" and op0.get("reg") in reg_loads:
                    matched_glob = reg_loads[op0["reg"]]
        if matched_glob is not None and direct_calls == 0:
            wrappers[tgt] = resolved[matched_glob]

    return wrappers, {w: call_sites[w] for w in wrappers}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Second-pass dynamic API resolver & call-site rewriter for devirtualized VM C drivers."
    )
    parser.add_argument("--binary", required=True, type=Path, help="Path to devirtualized .sys binary (e.g. devirt.sys)")
    parser.add_argument("--out", required=True, type=Path, help="Path to write API-resolved patched .sys binary")
    parser.add_argument("--workspace", type=Path, default=None, help="Optional Karyo workspace path")
    parser.add_argument("--resolver", type=lambda x: int(x, 0), default=None, help="Optional API resolver helper VA")
    parser.add_argument("--dll", default="ntoskrnl.exe", help="Import DLL name for newly resolved APIs (default: ntoskrnl.exe)")
    args = parser.parse_args()

    in_pe = args.binary.expanduser().resolve()
    out_pe = args.out.expanduser().resolve()
    ws_path = args.workspace.resolve() if args.workspace else Path("/tmp/karyo_vm_c_resolve_apis.karyo")
    if ws_path.exists():
        shutil.rmtree(ws_path)

    t0 = time.perf_counter()
    print(f"[*] Opening {in_pe.name} in Karyo workspace {ws_path}...")
    proj = karyo.create(in_pe, ws_path)
    secs = {s["name"]: s for s in proj.sections}
    text_lo = secs[".text"]["va"]
    text_hi = text_lo + max(secs[".text"]["virtual_size"], secs[".text"]["raw_size"])
    karyo_lo = secs[".karyo"]["va"] if ".karyo" in secs else None
    karyo_hi = (karyo_lo + max(secs[".karyo"]["virtual_size"], secs[".karyo"]["raw_size"])) if karyo_lo else None

    resolver_va, resolved = recover_resolved_api_globals(proj, text_lo, text_hi, args.resolver)
    print(f"[1] Recovered {len(resolved)} dynamically resolved API globals via resolver {resolver_va:#x}.")

    wrappers, call_sites = discover_wrappers_and_callers(proj, resolved, text_lo, text_hi, karyo_lo, karyo_hi)
    used_apis = sorted(set(wrappers.values()))
    existing_iat = {imp["name"] for imp in proj.imports}
    new_apis = [name for name in used_apis if name not in existing_iat]

    # Build rewrite map: every `call/jmp wrapper` site + every wrapper entry -> resolved API name.
    rewrites: dict[int, str] = {}
    for wva, api_name in wrappers.items():
        rewrites[wva] = api_name
        for call_va in call_sites[wva]:
            rewrites[call_va] = api_name

    print(
        f"[2] Discovered {len(wrappers)} API wrappers called {sum(len(s) for s in call_sites.values())} times "
        f"({len(used_apis) - len(new_apis)} existing IAT, {len(new_apis)} new {args.dll} imports)."
    )

    rep = proj.patch_binary(
        out_pe,
        add_imports={args.dll: new_apis} if new_apis else None,
        import_rewrites=rewrites,
    )
    print(
        f"[3] Wrote {out_pe} in {time.perf_counter() - t0:.2f}s: "
        f"{rep.import_rewrites_applied} rewrites applied, {len(rep.import_thunk_vas)} IAT thunks emitted."
    )

    ws_check = ws_path.with_name(ws_path.name + "_verify")
    if ws_check.exists():
        shutil.rmtree(ws_check)
    proj2 = karyo.create(out_pe, ws_check)
    print(f"[4] Verified {out_pe.name}: {len(proj2.imports)} total PE imports (was {len(proj.imports)}).")


if __name__ == "__main__":
    main()
