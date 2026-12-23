#!/usr/bin/env python3
"""
CLI-driven VM D (32-bit x86) devirtualizer using Karyo.
"""

import argparse
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "build" / "python", REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import karyo


def main():
    parser = argparse.ArgumentParser(description="VM D (x86) Devirtualizer (Karyo)")
    parser.add_argument(
        "--binary",
        type=Path,
        required=True,
        help="Path to target x86 PE binary",
    )
    parser.add_argument(
        "--vm-section",
        type=str,
        default=None,
        help="Optional explicit VM section name (auto-detected if omitted)",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Path to Karyo SQLite workspace (defaults to /tmp/karyo_vm_d_devirt.karyo)",
    )
    parser.add_argument(
        "--out-ir",
        type=Path,
        default=None,
        help="Path to output recovered LLVM IR (.ll) file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Path to emit patched native PE32 .exe binary",
    )
    args = parser.parse_args()

    binary_path = args.binary
    if not binary_path.exists():
        raise FileNotFoundError(f"Target binary not found at {binary_path}")

    ws_path = args.workspace
    if ws_path is None:
        ws_path = Path("/tmp/karyo_vm_d_devirt.karyo")
    if ws_path.exists():
        import shutil
        if ws_path.is_dir():
            shutil.rmtree(ws_path)
        else:
            ws_path.unlink()

    print(f"[*] Opening project: {binary_path} (workspace: {ws_path})")
    proj = karyo.create(binary_path, ws_path)

    # 2. Locate .text and VM executable sections
    text_sec = None
    vm_sec = None
    entry_insns = proj.disasm(0x40C890, max_insns=4)
    entry_tgt = (
        entry_insns[0]["direct_target"]
        if entry_insns and entry_insns[0]["mnemonic"] == "jmp"
        else None
    )
    for s in proj.sections:
        if s["name"] == ".text":
            text_sec = s
        elif args.vm_section is not None and s["name"] == args.vm_section:
            vm_sec = s
        elif args.vm_section is None and "x" in s.get("perm", ""):
            lo = s["va"]
            hi = lo + max(s["virtual_size"], s["raw_size"])
            if entry_tgt is not None and lo <= entry_tgt < hi:
                vm_sec = s
            elif vm_sec is None:
                vm_sec = s

    if text_sec is None or vm_sec is None:
        raise RuntimeError("Could not find .text or VM executable section in binary")

    text_lo = text_sec["va"]
    text_hi = text_lo + max(text_sec["virtual_size"], text_sec["raw_size"])
    vm_lo = vm_sec["va"]
    vm_hi = vm_sec["va"] + max(vm_sec["virtual_size"], vm_sec["raw_size"])

    internal_ranges = [(vm_lo, vm_hi), (0x40C890, 0x40C90A)]
    external_ranges = [(text_lo, 0x40C890), (0x40C90A, text_hi)]

    print(f"[*] .text range: {hex(text_lo)} - {hex(text_hi)}")
    print(f"[*] VM section ({vm_sec['name']}) range: {hex(vm_lo)} - {hex(vm_hi)}")

    # 3. Resolve IAT synthetic target VAs dynamically
    callee_effects = {}
    for imp in proj.imports:
        iat_va = imp.get("iat_va", 0)
        func_name = imp.get("name", "")
        if iat_va != 0 and func_name:
            # Read 4 bytes from IAT using overlay or project
            data = proj.overlay.read(iat_va, 4)
            if data and len(data) == 4:
                target_va = struct.unpack("<I", data)[0]
                if func_name == "GetTickCount":
                    callee_effects[target_va] = ("GetTickCount", 0, 0)
                elif func_name == "MessageBoxW":
                    callee_effects[target_va] = ("MessageBoxW", 4, 16)

    # Add sub_401000 swprintf_s wrapper
    callee_effects[0x401000] = ("sub_401000", 4)
    print(f"[*] Resolved callee effects for call boundary: {list(callee_effects.values())}")

    # 4. Prepare overlay
    ov = proj.overlay
    # Stack sentinel return address
    ov.add_const(0x0018FF00, struct.pack("<I", 0x0018FFFF), label="ret_slot")
    # g_pMainWnd at 0x00415F08 referencing 0x00415F10
    ov.add_const(0x00415F08, struct.pack("<IIII", 0x00415F10, 0, 0, 0), label="g_pMainWnd")

    # 5. Run concolic exploration
    print("[*] Starting concolic exploration for devirt_vm_d at 0x40c890...")
    cfg = karyo.ConcolicConfig(
        entry_va=0x40C890,
        func_name="devirt",
        fresh_stack=False,
        stack_base=0x00180000,
        stack_top=0x0018FF00,
        sentinel_va=0x0018FFFF,
        initial_regs={"esp": 0x0018FF00},
        num_args=0,
        symbolic_caller_stack_args=False,
        memory=karyo.ConcolicMemorySpec(
            arenas=[karyo.MemoryArena("stack", 0x00180000, 0x10000)],
        ),
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.reg("esi"),
            key_exprs=[karyo.StateExpr.reg("edi"), karyo.StateExpr.reg("ebx"), karyo.StateExpr.reg("ebp")],
            track_rsp_in_ranges=internal_ranges,
            dispatcher_stack_window=0xD0,
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=0x40C895,
            internal_ranges=internal_ranges,
            external_ranges=external_ranges,
            callee_effects=callee_effects,
            stack_out_param_sync_bytes=0,
        ),
        budgets=karyo.ConcolicBudgetSpec(max_nodes=25000, max_node_revisits=16),
        post_opt=karyo.ConcolicPostOptSpec(run_cobra_mba=False),
    )

    with proj.experiment("devirt_vm_d") as exp:
        res = proj.explore_concolic(cfg, overlay=ov)
        valid, err = res.ir.verify()
        if not valid:
            print(f"[!] Warning: Lifted IR verification failed: {err}")
        else:
            print("[+] Lifted IR verified successfully.")
        exp.commit("Recovered VM D devirtualized IR", metrics=res.ir.metrics.to_dict())

    # 6. Print exploration metrics and IR text
    print("\n--- Exploration Metrics ---")
    print(f"Nodes Emitted: {res.nodes_emitted}")
    print(f"Unique VStates: {res.unique_vstates}")
    print(f"External Calls: {res.external_calls}")
    print(f"VM Exits: {res.vm_exits}")
    print(f"IR Metrics: {res.ir.metrics.to_dict()}")

    print("\n--- Recovered LLVM IR ---")
    ir_text = res.ir.text
    print(ir_text)

    # 7. Optionally write --out-ir and/or emit --out patched PE binary
    if args.out_ir:
        args.out_ir.write_text(ir_text)
        print(f"[+] Wrote LLVM IR to {args.out_ir}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print(f"[+] Patching binary to {args.out}...")
        report = proj.patch_binary(
            args.out,
            functions=[res],
            extra_symbols={"sub_401000": 0x401000},
        )
        print(f"[+] Patch successful! Karyo section VA: {hex(report.karyo_section_va)}, size: {report.karyo_section_size}")


if __name__ == "__main__":
    main()
