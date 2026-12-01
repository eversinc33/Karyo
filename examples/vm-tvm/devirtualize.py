#!/usr/bin/env python3
"""Generic Tencent VM (.tvm0) x64 devirtualizer built using ONLY Karyo's Python API.

Supports both targeted entry-point devirtualization (`GsDriverEntry` + `DriverEntry`)
and full-binary batch devirtualization (`--all`) across every `.tvm*`-protected function.

How it works:
  1. Opens the PE32+ binary in a Karyo workspace and locates `.tvm*` plus native code
     sections (`.text`, `INIT`, `PAGE`, etc.).
  2. Scans `.tvm*` for TVM's branchless `popfq; [REX] setcc <reg8>` condition handlers and
     replaces them in an in-memory `OverlayMap` with equivalent native `jcc` trampolines
     that tag a promoted 1-byte scratch arena (`key_exprs=[StateExpr.mem(tag_va, 1)]`).
  3. TVM reads its own `.tvm*` code bytes as RIP-relative MBA constants; any RIP-relative
     memory read in `.tvm*` overlapping a patched `setcc` span is automatically redirected
     in the overlay to a shadow copy of the original unpatched bytes.
  4. Runs Karyo's `ConcolicExplorer` (single or `explore_concolic_batch`) with TVM's
     stack-anchored VIP (`[rbp+0x60]`), verifies every lifted LLVM IR module, and
     optionally dumps `.ll` files and emits a patched native PE/driver binary.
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

# Map 8-bit register names used by TVM `setcc <reg8>` handlers to `mov <reg8>, 0/1`.
REG8_MOV: dict[str, tuple[bytes, bytes]] = {
    "al": (b"\xb0\x00", b"\xb0\x01"),
    "cl": (b"\xb1\x00", b"\xb1\x01"),
    "dl": (b"\xb2\x00", b"\xb2\x01"),
    "bl": (b"\xb3\x00", b"\xb3\x01"),
    "spl": (b"\x40\xb4\x00", b"\x40\xb4\x01"),
    "bpl": (b"\x40\xb5\x00", b"\x40\xb5\x01"),
    "sil": (b"\x40\xb6\x00", b"\x40\xb6\x01"),
    "dil": (b"\x40\xb7\x00", b"\x40\xb7\x01"),
    "r8b": (b"\x41\xb0\x00", b"\x41\xb0\x01"),
    "r9b": (b"\x41\xb1\x00", b"\x41\xb1\x01"),
    "r10b": (b"\x41\xb2\x00", b"\x41\xb2\x01"),
    "r11b": (b"\x41\xb3\x00", b"\x41\xb3\x01"),
    "r12b": (b"\x41\xb4\x00", b"\x41\xb4\x01"),
    "r13b": (b"\x41\xb5\x00", b"\x41\xb5\x01"),
    "r14b": (b"\x41\xb6\x00", b"\x41\xb6\x01"),
    "r15b": (b"\x41\xb7\x00", b"\x41\xb7\x01"),
}


def align(v: int, a: int = 0x1000) -> int:
    return (v + a - 1) & ~(a - 1)


def install_setcc_fork_trampolines(
    proj: karyo.Project,
    ov: karyo.OverlayMap,
    tvm_lo: int,
    tvm_hi: int,
) -> tuple[int, int, int, int, int]:
    """Patch TVM `popfq; [REX] setcc <reg8>` sites in `ov` into native `jcc` trampolines
    and shadow-relocate any RIP-relative MBA constant reads overlapping the patched spans.

    Returns (tramp_base, tramp_size, tag_va, patched_count, relocated_mba_refs).
    """
    orig_tvm = proj.overlay.read_bytes(tvm_lo, tvm_hi - tvm_lo)
    tramp_base = align(tvm_hi, 0x1000)
    shadow_base = tramp_base + 0x8000
    tag_va = tramp_base + 0x10000
    ov.add_mutable(tag_va, b"\x00" * 8, label="tvm_branch_tag")

    # Discover both non-REX (`9D 0F 9x`) and REX-prefixed (`9D 4x 0F 9x`) `popfq; setcc` sites.
    popfq_setcc: dict[int, tuple[int, str]] = {}
    for op in range(0x90, 0xA0):
        for h in proj.find_pattern(f"9D 0F {op:02X}", va_range=(tvm_lo, tvm_hi)):
            insns = proj.disasm(h + 1, max_insns=1)
            if insns and insns[0]["mnemonic"].startswith("set"):
                popfq_setcc[h + 1] = (op, insns[0]["text"])
        for rex in (0x40, 0x41, 0x44, 0x45):
            for h in proj.find_pattern(f"9D {rex:02X} 0F {op:02X}", va_range=(tvm_lo, tvm_hi)):
                insns = proj.disasm(h + 1, max_insns=1)
                if insns and insns[0]["mnemonic"].startswith("set"):
                    popfq_setcc[h + 1] = (op, insns[0]["text"])

    tramp_buf = bytearray()
    patched_spans: list[tuple[int, int]] = []
    for va in sorted(popfq_setcc):
        op, txt = popfq_setcc[va]
        reg8 = txt.split()[-1]
        if reg8 not in REG8_MOV:
            continue
        insns = proj.disasm(va, max_insns=5)
        if len(insns) < 3:
            continue

        # Copy instructions following `setcc` until total patched span >= 5 bytes (for jmp rel32).
        copied = bytearray()
        end_va = insns[1]["va"]
        k = 1
        while end_va - va < 5 and k < len(insns):
            next_va = insns[k + 1]["va"] if k + 1 < len(insns) else insns[k]["va"] + 1
            copied.extend(orig_tvm[insns[k]["va"] - tvm_lo : next_va - tvm_lo])
            end_va = next_va
            k += 1
        if end_va - va < 5:
            continue

        tramp_va = tramp_base + len(tramp_buf)
        jcc_op = 0x70 + (op - 0x90)
        m0, m1 = REG8_MOV[reg8]

        # Emit:
        #   jcc taken
        #   mov <reg8>, 0
        #   mov byte ptr [rip + disp_to_tag], 0
        #   jmp done
        # taken:
        #   mov <reg8>, 1
        #   mov byte ptr [rip + disp_to_tag], 1
        # done:
        #   <copied>
        #   jmp end_va
        false_len = len(m0) + 7 + 2
        true_len = len(m1) + 7
        stub = bytearray()
        stub.extend(bytes([jcc_op, false_len]))
        stub.extend(m0)
        disp0 = tag_va - (tramp_va + len(stub) + 7)
        stub.extend(b"\xc6\x05" + struct.pack("<i", disp0) + b"\x00")
        stub.extend(bytes([0xEB, true_len]))
        stub.extend(m1)
        disp1 = tag_va - (tramp_va + len(stub) + 7)
        stub.extend(b"\xc6\x05" + struct.pack("<i", disp1) + b"\x01")
        stub.extend(copied)
        jmp_back_disp = end_va - (tramp_va + len(stub) + 5)
        stub.extend(b"\xe9" + struct.pack("<i", jmp_back_disp))
        tramp_buf.extend(stub)

        patch_bytes = (b"\xe9" + struct.pack("<i", tramp_va - (va + 5))).ljust(end_va - va, b"\x90")
        ov.add_const(va, patch_bytes, label=f"tvm_setcc_fork_{va:x}")
        patched_spans.append((va, end_va))

    if tramp_buf:
        ov.add_const(tramp_base, bytes(tramp_buf), label="tvm_setcc_trampolines")

    # TVM uses its own `.tvm*` code bytes as RIP-relative MBA constant pools.
    # Redirect any RIP-relative read in `.tvm*` that overlaps a patched `setcc` span
    # to a shadow copy of the original unpatched bytes so arithmetic stays bit-exact.
    shadow_buf = bytearray()
    relocated_refs = 0
    if patched_spans:
        for off in range(len(orig_tvm) - 5):
            if (orig_tvm[off] & 0xC7) == 0x05:  # ModRM mod=00, rm=101 (RIP-relative disp32)
                disp = struct.unpack_from("<i", orig_tvm, off + 1)[0]
                tgt = tvm_lo + off + 5 + disp
                if tvm_lo <= tgt <= tvm_hi - 8 and any(lo - 7 <= tgt < hi for lo, hi in patched_spans):
                    shadow_va = shadow_base + len(shadow_buf)
                    shadow_buf.extend(orig_tvm[tgt - tvm_lo : tgt - tvm_lo + 8])
                    new_disp = shadow_va - (tvm_lo + off + 5)
                    ov.add_const(tvm_lo + off + 1, struct.pack("<i", new_disp), label=f"tvm_mba_reloc_{tvm_lo+off:x}")
                    relocated_refs += 1
        if shadow_buf:
            ov.add_const(shadow_base, bytes(shadow_buf), label="tvm_mba_shadow_pool")

    return tramp_base, len(tramp_buf), tag_va, len(patched_spans), relocated_refs


def discover_tvm_pdata_functions(
    proj: karyo.Project, tvm_lo: int, tvm_hi: int
) -> list[karyo.PDataEntry]:
    """Return all `.pdata` entries outside `.tvm*` whose entry jumps into `.tvm*`."""
    out: list[karyo.PDataEntry] = []
    for p in proj.pdata_entries:
        if tvm_lo <= p.start_va < tvm_hi or p.end_va <= p.start_va:
            continue
        insns = proj.disasm(p.start_va, max_insns=4)
        if insns and insns[0]["mnemonic"] == "jmp" and insns[0]["direct_target"] is not None:
            if tvm_lo <= insns[0]["direct_target"] < tvm_hi:
                out.append(p)
    return out


def pdata_end_for(proj: karyo.Project, va: int, default_size: int = 0x40) -> int:
    for p in proj.pdata_entries:
        if p.start_va <= va < p.end_va:
            return p.end_va
    return va + default_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generic Tencent VM (.tvm0) x64 devirtualizer using Karyo."
    )
    parser.add_argument("--binary", required=True, type=Path, help="Path to input PE/driver binary")
    parser.add_argument("--workspace", type=Path, default=None, help="Path to Karyo workspace directory")
    parser.add_argument("--all", action="store_true", help="Devirtualize ALL .tvm*-protected .pdata functions in batch")
    parser.add_argument(
        "--driver-entry",
        "--func",
        dest="target_va",
        type=lambda x: int(x, 0),
        default=None,
        help="Target a specific virtualized function VA (default: GsDriverEntry + auto-discovered DriverEntry)",
    )
    parser.add_argument("--no-cobra", action="store_true", help="Skip CoBRA MBA pass (faster in --all batch mode)")
    parser.add_argument("--dump-ir", type=Path, default=None, help="Directory to write recovered .ll IR files")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write patched native PE/.sys binary")
    args = parser.parse_args()

    binary_path = args.binary.expanduser().resolve()
    if not binary_path.exists():
        print(f"Error: binary {binary_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    ws_path = args.workspace.resolve() if args.workspace else Path("/tmp/karyo_tvm_devirt.karyo")
    if ws_path.exists():
        shutil.rmtree(ws_path)

    t0 = time.perf_counter()
    print(f"[*] Creating Karyo workspace at {ws_path} for {binary_path.name}...")
    proj = karyo.create(binary_path, ws_path)

    # Locate the `.tvm*` section and all other executable code sections.
    tvm_sec = next((s for s in proj.sections if s["name"].lower().startswith(".tvm")), None)
    if tvm_sec is None:
        print("Error: no .tvm* section found in binary.", file=sys.stderr)
        sys.exit(1)

    tvm_lo = tvm_sec["va"]
    tvm_hi = tvm_lo + align(max(tvm_sec["virtual_size"], tvm_sec["raw_size"]))

    native_call_ranges: list[tuple[int, int]] = []
    text_range: tuple[int, int] | None = None
    for s in proj.sections:
        if s["name"] == tvm_sec["name"]:
            continue
        if "x" in s.get("perm", ""):
            lo = s["va"]
            hi = lo + align(max(s["virtual_size"], s["raw_size"]))
            native_call_ranges.append((lo, hi))
            if s["name"] == ".text":
                text_range = (lo, hi)

    # Install in-memory `setcc` -> `jcc` fork trampolines + MBA shadow relocations.
    ov = proj.overlay
    tramp_base, tramp_sz, tag_va, n_patched, n_reloc = install_setcc_fork_trampolines(proj, ov, tvm_lo, tvm_hi)
    vm_ranges = [(tvm_lo, tvm_hi), (tramp_base, tramp_base + max(tramp_sz, 0x100))]
    print(
        f"[1] Patched {n_patched} TVM `popfq; setcc` handlers into {tramp_sz}B trampolines at {tramp_base:#x} "
        f"(relocated {n_reloc} overlapping MBA constant reads)."
    )

    def make_config(va: int, name: str, num_args: int = 4, end_va: int | None = None) -> karyo.ConcolicConfig:
        return karyo.ConcolicConfig(
            entry_va=va,
            func_name=name,
            num_args=num_args,
            arenas=[karyo.MemoryArena("tvm_branch_tag", tag_va, 8)],
            node_key=karyo.NodeKeySpec(
                vpc_expr=karyo.StateExpr.reg_mem("rbp", 0x60, 8),
                key_exprs=[karyo.StateExpr.mem(tag_va, 1)],
                track_rsp_in_ranges=vm_ranges,
                hash_tos_in_vm_ranges=True,
            ),
            call_boundary=karyo.CallBoundarySpec(
                entry_va=va,
                entry_end_va=end_va if end_va is not None else pdata_end_for(proj, va),
                vm_ranges=vm_ranges,
                native_call_ranges=native_call_ranges,
            ),
            max_nodes=50000,
            max_node_revisits=16,
            optimize=True,
            run_cobra_mba=not args.no_cobra,
        )

    results: list[tuple[str, int, karyo.ConcolicResult]] = []

    if args.all:
        vm_funcs = discover_tvm_pdata_functions(proj, tvm_lo, tvm_hi)
        print(f"[2] Discovered {len(vm_funcs)} TVM-virtualized .pdata functions; starting batch devirtualization...")
        t_batch = time.perf_counter()
        cfgs = [
            make_config(
                p.start_va,
                "GsDriverEntry" if p.start_va == proj.entry_point else f"sub_{p.start_va:x}",
                num_args=2 if p.start_va == proj.entry_point else 4,
                end_va=p.end_va,
            )
            for p in vm_funcs
        ]
        with proj.experiment("devirt_all_tvm") as exp:
            batch_res = proj.explore_concolic_batch(cfgs, overlay=ov)
            clean_cnt = 0
            for p, res in zip(vm_funcs, batch_res):
                ok, err = res.ir.verify()
                if not ok:
                    print(f"Error: IR verification failed on {p.start_va:#x}: {err}", file=sys.stderr)
                    sys.exit(1)
                if res.vm_exits > 0:
                    clean_cnt += 1
                nm = "GsDriverEntry" if p.start_va == proj.entry_point else f"sub_{p.start_va:x}"
                results.append((nm, p.start_va, res))
            exp.commit(f"Devirtualized {len(results)} TVM functions")
        dt_b = time.perf_counter() - t_batch
        print(
            f"[2] Devirtualized and verified {len(results)}/{len(vm_funcs)} functions "
            f"({clean_cnt} with clean exits) in {dt_b:.2f}s ({(dt_b/max(len(results),1))*1000:.1f}ms/fn avg)."
        )
    else:
        with proj.experiment("devirt_tvm_entry") as exp:
            gs_va = proj.entry_point
            t_gs = time.perf_counter()
            gs_res = proj.explore_concolic(make_config(gs_va, "GsDriverEntry", num_args=2), overlay=ov)
            ok, err = gs_res.ir.verify()
            if not ok:
                print(f"Error: GsDriverEntry IR verification failed: {err}", file=sys.stderr)
                sys.exit(1)
            results.append(("GsDriverEntry", gs_va, gs_res))
            print(
                f"[2] GsDriverEntry ({gs_va:#x}) devirtualized in {(time.perf_counter() - t_gs)*1000:.1f}ms: "
                f"{gs_res.unique_vstates} vstates -> {gs_res.ir.metrics.block_count} blocks, "
                f"{gs_res.ir.metrics.insn_count} insns"
            )

            de_va = args.target_va
            if de_va is None and text_range is not None:
                t_lo, t_hi = text_range
                text_targets = [va for va in gs_res.ir.external_call_targets if t_lo <= va < t_hi]
                if text_targets:
                    de_va = text_targets[-1]

            if de_va is not None and de_va != gs_va:
                name = "DriverEntry" if args.target_va is None else f"sub_{de_va:x}"
                t_de = time.perf_counter()
                de_res = proj.explore_concolic(make_config(de_va, name, num_args=4), overlay=ov)
                ok, err = de_res.ir.verify()
                if not ok:
                    print(f"Error: {name} IR verification failed: {err}", file=sys.stderr)
                    sys.exit(1)
                results.append((name, de_va, de_res))
                print(
                    f"[3] {name} ({de_va:#x}) devirtualized in {(time.perf_counter() - t_de)*1000:.1f}ms: "
                    f"{de_res.unique_vstates} vstates -> {de_res.ir.metrics.block_count} blocks, "
                    f"{de_res.ir.metrics.insn_count} insns, {de_res.vm_exits} exits"
                )

            exp.commit("Devirtualized TVM entry functions")

        for name, va, res in results:
            print(f"\n================ {name} ({va:#x}) ================")
            print(res.ir.text)

    if args.dump_ir:
        args.dump_ir.mkdir(parents=True, exist_ok=True)
        for name, va, res in results:
            out_ll = args.dump_ir / f"{name}_{va:x}.ll"
            out_ll.write_text(res.ir.text)
        print(f"[*] Wrote {len(results)} LLVM IR files to {args.dump_ir}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        rep = proj.patch_binary(args.out, functions=[r for _, _, r in results])
        print(
            f"[*] Patched {len(results)} functions to {args.out} "
            f"(.karyo @ {rep.karyo_section_va:#x}, {rep.karyo_section_size} bytes)"
        )

    print(f"\n[*] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
