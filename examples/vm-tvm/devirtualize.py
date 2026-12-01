#!/usr/bin/env python3
"""Devirtualize GsDriverEntry and DriverEntry in a Tencent VM (.tvm0) x64 driver using Karyo.

Built using ONLY Karyo's Python API (import karyo).

How it works:
  1. Opens the PE32+ driver in a Karyo workspace and locates `.text`, `INIT`, and `.tvm0`.
  2. Scans `.tvm0` for TVM's branchless `popfq; setcc <reg8>` condition-flag handlers and
     replaces them in an in-memory overlay with equivalent native `jcc` trampolines that
     write a 1-byte branch-polarity tag into a promoted scratch arena. This allows Karyo's
     ConcolicExplorer to fork on virtual conditional branches and keep both arms' VIPs
     concrete in `NodeKey`.
  3. Devirtualizes `GsDriverEntry` (the PE entry point), automatically discovers the
     tail-called `DriverEntry` VA from its recovered IR, and devirtualizes `DriverEntry`
     into clean, verified LLVM IR.
  4. Optionally dumps the recovered `.ll` files and emits a patched native `.sys` binary.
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
}


def align(v: int, a: int = 0x1000) -> int:
    return (v + a - 1) & ~(a - 1)


def install_setcc_fork_trampolines(
    proj: karyo.Project,
    ov: karyo.OverlayMap,
    tvm_lo: int,
    tvm_hi: int,
) -> tuple[int, int, int, int]:
    """Patch TVM `popfq; setcc <reg8>` sites in `ov` into native `jcc` trampolines.

    Returns (tramp_base, tramp_size, tag_va, patched_count).
    """
    tramp_base = align(tvm_hi, 0x1000)
    tag_va = tramp_base + 0x10000
    ov.add_mutable(tag_va, b"\x00" * 8, label="tvm_branch_tag")

    popfq_setcc: list[tuple[int, int, str]] = []
    for op in range(0x90, 0xA0):
        for h in proj.find_pattern(f"9D 0F {op:02X}", va_range=(tvm_lo, tvm_hi)):
            insns = proj.disasm(h + 1, max_insns=1)
            if insns and insns[0]["mnemonic"].startswith("set"):
                popfq_setcc.append((h + 1, op, insns[0]["text"]))

    tramp_buf = bytearray()
    patched = 0
    for va, op, txt in popfq_setcc:
        reg8 = txt.split()[-1]
        if reg8 not in REG8_MOV:
            continue
        insns = proj.disasm(va, max_insns=4)
        if len(insns) < 3:
            continue

        # Copy instructions following `setcc` until total patched span >= 5 bytes (for jmp rel32).
        copied = bytearray()
        end_va = insns[1]["va"]
        k = 1
        while end_va - va < 5 and k < len(insns):
            next_va = insns[k + 1]["va"] if k + 1 < len(insns) else insns[k]["va"] + 1
            copied.extend(proj.overlay.read_bytes(insns[k]["va"], next_va - insns[k]["va"]))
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
        patched += 1

    if tramp_buf:
        ov.add_const(tramp_base, bytes(tramp_buf), label="tvm_setcc_trampolines")
    return tramp_base, len(tramp_buf), tag_va, patched


def pdata_end_for(proj: karyo.Project, va: int, default_size: int = 0x40) -> int:
    for p in proj.pdata_entries:
        if p.start_va <= va < p.end_va:
            return p.end_va
    return va + default_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Devirtualize DriverEntry in a Tencent VM (.tvm0) x64 driver using Karyo."
    )
    parser.add_argument("--binary", required=True, type=Path, help="Path to input .sys driver binary")
    parser.add_argument("--workspace", type=Path, default=None, help="Path to Karyo workspace directory")
    parser.add_argument("--dump-ir", type=Path, default=None, help="Directory to write recovered .ll IR files")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write patched native .sys binary")
    parser.add_argument(
        "--driver-entry",
        type=lambda x: int(x, 0),
        default=None,
        help="Override DriverEntry VA (default: auto-discovered from GsDriverEntry)",
    )
    args = parser.parse_args()

    binary_path = args.binary.expanduser().resolve()
    if not binary_path.exists():
        print(f"Error: binary {binary_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    ws_path = args.workspace.resolve() if args.workspace else Path("/tmp/karyo_tvm_driverentry.karyo")
    if ws_path.exists():
        shutil.rmtree(ws_path)

    t0 = time.perf_counter()
    print(f"[*] Creating Karyo workspace at {ws_path} for {binary_path.name}...")
    proj = karyo.create(binary_path, ws_path)

    sections = {s["name"]: s for s in proj.sections}
    if ".tvm0" not in sections:
        print("Error: .tvm0 section not found in binary.", file=sys.stderr)
        sys.exit(1)

    tvm_sec = sections[".tvm0"]
    tvm_lo = tvm_sec["va"]
    tvm_hi = tvm_lo + align(max(tvm_sec["virtual_size"], tvm_sec["raw_size"]))

    native_call_ranges: list[tuple[int, int]] = []
    for name in (".text", "INIT"):
        if name in sections:
            s = sections[name]
            lo = s["va"]
            hi = lo + align(max(s["virtual_size"], s["raw_size"]))
            native_call_ranges.append((lo, hi))

    # Install in-memory `setcc` -> `jcc` fork trampolines for TVM conditional branches.
    ov = proj.overlay
    tramp_base, tramp_sz, tag_va, n_patched = install_setcc_fork_trampolines(proj, ov, tvm_lo, tvm_hi)
    vm_ranges = [(tvm_lo, tvm_hi), (tramp_base, tramp_base + max(tramp_sz, 0x100))]
    print(f"[1] Patched {n_patched} TVM `popfq; setcc` handlers into {tramp_sz}B trampolines at {tramp_base:#x}.")

    def make_config(va: int, name: str) -> karyo.ConcolicConfig:
        return karyo.ConcolicConfig(
            entry_va=va,
            func_name=name,
            num_args=2,
            arenas=[karyo.MemoryArena("tvm_branch_tag", tag_va, 8)],
            node_key=karyo.NodeKeySpec(
                vpc_expr=karyo.StateExpr.reg_mem("rbp", 0x60, 8),
                key_exprs=[karyo.StateExpr.mem(tag_va, 1)],
                track_rsp_in_ranges=vm_ranges,
                hash_tos_in_vm_ranges=True,
            ),
            call_boundary=karyo.CallBoundarySpec(
                entry_va=va,
                entry_end_va=pdata_end_for(proj, va),
                vm_ranges=vm_ranges,
                native_call_ranges=native_call_ranges,
            ),
            max_nodes=50000,
            max_node_revisits=16,
            optimize=True,
            run_cobra_mba=True,
        )

    results = []
    with proj.experiment("devirt_tvm_driverentry") as exp:
        # Step A: Devirtualize PE entry point (GsDriverEntry).
        gs_va = proj.entry_point
        t_gs = time.perf_counter()
        gs_res = proj.explore_concolic(make_config(gs_va, "GsDriverEntry"), overlay=ov)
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

        # Step B: Discover the real DriverEntry VA from GsDriverEntry's external calls (or use --driver-entry).
        de_va = args.driver_entry
        if de_va is None:
            text_lo, text_hi = native_call_ranges[0]
            text_targets = [va for va in gs_res.ir.external_call_targets if text_lo <= va < text_hi]
            if text_targets:
                de_va = text_targets[-1]

        if de_va is not None and de_va != gs_va:
            t_de = time.perf_counter()
            de_res = proj.explore_concolic(make_config(de_va, "DriverEntry"), overlay=ov)
            ok, err = de_res.ir.verify()
            if not ok:
                print(f"Error: DriverEntry IR verification failed: {err}", file=sys.stderr)
                sys.exit(1)
            results.append(("DriverEntry", de_va, de_res))
            print(
                f"[3] DriverEntry ({de_va:#x}) devirtualized in {(time.perf_counter() - t_de)*1000:.1f}ms: "
                f"{de_res.unique_vstates} vstates -> {de_res.ir.metrics.block_count} blocks, "
                f"{de_res.ir.metrics.insn_count} insns, {de_res.vm_exits} exits"
            )

        exp.commit("Devirtualized TVM GsDriverEntry and DriverEntry")

    for name, va, res in results:
        print(f"\n================ {name} ({va:#x}) ================")
        print(res.ir.text)

    if args.dump_ir:
        args.dump_ir.mkdir(parents=True, exist_ok=True)
        for name, va, res in results:
            out_ll = args.dump_ir / f"{name}_{va:x}.ll"
            out_ll.write_text(res.ir.text)
            print(f"[*] Wrote {out_ll}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        rep = proj.patch_binary(args.out, functions=[r for _, _, r in results])
        print(
            f"[*] Patched binary written to {args.out} "
            f"(.karyo @ {rep.karyo_section_va:#x}, {rep.karyo_section_size} bytes)"
        )

    print(f"\n[*] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
