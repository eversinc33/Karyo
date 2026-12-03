#!/usr/bin/env python3
"""EasyAntiCheat (EAC) x64 DriverEntry devirtualizer built from scratch on Karyo's native APIs.

Pipeline:
  1. Fast single-target workspace creation (`karyo.create(..., discover_functions=False)`),
     auto-discovering `.text`, EAC's VM section(s), and `DriverEntry` from `GsDriverEntry`.
  2. VPC-sensitive concolic exploration with fast discovery-round optimization
     (`ConcolicConfig.opt_pipeline`) and site-scoped resumption (`resume_from` + `resume_ir` +
     `site_targets`), using `r12`-anchored VM context keys (`[r12 + 0x190]`, `[r12 + 0x198/0x199]`).
  3. Native structured IR cleanup (zero regex IR rewriting):
       - Sound SplitMix64 hash-collision opaque predicate folding (`ir.blocks`, `ir.sccs("cfg")`, `ir.fold_icmp`)
       - Covered switch default pruning (`ir.prune_covered_switches`)
       - Boolean-cone target harvesting (`ir.eval_boolean_cone(..., strict_01=True)`)
       - Overlapping `i128` / `<2 x i64>` alloca splitting (`ir.split_overlapping_allocas`)
       - Constant-folded indirect call canonicalization (`ir.canonicalize_constant_calls`)
       - Bounded CoBRA MBA simplification (`ir.cobra_simplify(..., total_timeout_ms=5000, max_exprs=200)`)
  4. Generic Unicorn API-hash resolution (`proj.emulate(..., input_case=...)` against a synthetic
     `ntoskrnl.exe` PE32+ export table) with native `ir.replace_call_with_iat(...)` and real PE IAT
     import emission via `proj.patch_binary(..., add_imports=...)`.
"""
from __future__ import annotations

import argparse
import dataclasses
import re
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

MASK64 = (1 << 64) - 1

NTOSKRNL_EXPORTS: tuple[str, ...] = tuple(
    sorted(
        {
            "ZwOpenKey", "ZwOpenKeyEx", "ZwCreateKey", "ZwQueryValueKey", "ZwSetValueKey",
            "ZwDeleteKey", "ZwDeleteValueKey", "ZwEnumerateKey", "ZwEnumerateValueKey",
            "ZwQueryKey", "ZwFlushKey", "ZwClose", "ZwCreateFile", "ZwOpenFile", "ZwReadFile",
            "ZwWriteFile", "ZwQueryInformationFile", "ZwSetInformationFile",
            "ZwQueryDirectoryFile", "ZwDeleteFile", "ZwDeviceIoControlFile", "ZwFsControlFile",
            "ZwCreateSection", "ZwOpenSection", "ZwMapViewOfSection", "ZwUnmapViewOfSection",
            "ZwQuerySystemInformation", "ZwSetSystemInformation", "ZwQueryInformationProcess",
            "ZwSetInformationProcess", "ZwQueryInformationThread", "ZwOpenProcess",
            "ZwOpenThread", "ZwTerminateProcess", "ZwAllocateVirtualMemory",
            "ZwFreeVirtualMemory", "ZwProtectVirtualMemory", "ZwQueryVirtualMemory",
            "ZwLoadDriver", "ZwUnloadDriver", "ZwDuplicateObject", "ZwQueryObject",
            "ZwQuerySymbolicLinkObject", "ZwOpenSymbolicLinkObject", "ZwOpenDirectoryObject",
            "ZwQueryDirectoryObject", "ZwCreateEvent", "ZwOpenEvent", "ZwSetEvent",
            "ZwWaitForSingleObject", "ZwCreateMutant", "ZwOpenMutant", "ZwReleaseMutant",
            "ZwQueryPerformanceCounter", "NtOpenKey", "NtCreateKey", "NtQueryValueKey",
            "NtSetValueKey", "NtClose", "ExAllocatePool", "ExAllocatePool2",
            "ExAllocatePoolWithTag", "ExFreePool", "ExFreePoolWithTag", "ExGetPreviousMode",
            "ExQueueWorkItem", "ExInitializeResourceLite", "ExAcquireResourceExclusiveLite",
            "ExReleaseResourceLite", "ExDeleteResourceLite", "ExRegisterCallback",
            "ExUnregisterCallback", "IoCreateDevice", "IoCreateDeviceSecure", "IoDeleteDevice",
            "IoCreateSymbolicLink", "IoDeleteSymbolicLink", "IoGetDeviceObjectPointer",
            "IoGetRelatedDeviceObject", "IoAttachDeviceToDeviceStack", "IoDetachDevice",
            "IoCallDriver", "IoCompleteRequest", "IoBuildDeviceIoControlRequest",
            "IoBuildSynchronousFsdRequest", "IoAllocateIrp", "IoFreeIrp",
            "IoGetCurrentProcess", "IoRegisterShutdownNotification",
            "IoUnregisterShutdownNotification", "IoRegisterFsRegistrationChange",
            "IoCreateFile", "IoCreateFileEx", "IoCreateDriver", "IoDeleteDriver",
            "MmGetSystemRoutineAddress", "MmIsAddressValid", "MmMapIoSpace", "MmMapIoSpaceEx",
            "MmUnmapIoSpace", "MmCopyVirtualMemory", "MmCopyMemory", "MmGetPhysicalAddress",
            "MmGetVirtualForPhysical", "MmAllocateNonCachedMemory", "MmFreeNonCachedMemory",
            "MmAllocateContiguousMemory", "MmAllocateIndependentPages",
            "MmFreeIndependentPages", "MmProtectMdlSystemAddress", "MmSetPageProtection",
            "MmSystemRangeStart", "MmHighestUserAddress", "MmUserProbeAddress",
            "RtlInitUnicodeString", "RtlInitAnsiString", "RtlCreateUnicodeString",
            "RtlFreeUnicodeString", "RtlCopyUnicodeString", "RtlCompareUnicodeString",
            "RtlEqualUnicodeString", "RtlAppendUnicodeToString", "RtlAppendUnicodeStringToString",
            "RtlUpcaseUnicodeString", "RtlDowncaseUnicodeString", "RtlGetVersion",
            "RtlVerifyVersionInfo", "RtlQueryRegistryValues", "RtlWriteRegistryValue",
            "RtlDeleteRegistryValue", "RtlCheckRegistryKey", "RtlCreateRegistryKey",
            "PsLoadedModuleList", "PsLoadedModuleResource", "PsInitialSystemProcess",
            "PsCreateSystemThread", "PsTerminateSystemThread", "PsLookupProcessByProcessId",
            "PsLookupThreadByThreadId", "PsGetProcessImageFileName", "PsGetProcessPeb",
            "PsGetProcessSectionBaseAddress", "PsSetCreateProcessNotifyRoutine",
            "PsSetCreateProcessNotifyRoutineEx", "PsSetLoadImageNotifyRoutine",
            "PsSetCreateThreadNotifyRoutine", "ObRegisterCallbacks", "ObUnRegisterCallbacks",
            "KeInitializeApc", "KeInsertQueueApc", "KeInitializeDpc", "KeInsertQueueDpc",
            "KeInitializeTimer", "KeSetTimer", "KeCancelTimer",
            "KeQueryActiveProcessorCount", "KeQueryActiveProcessorCountEx",
            "KeIpiGenericCall", "KeGenericCallDpc", "KeSignalCallDpcDone",
            "KeSignalCallDpcSynchronize", "SeLocateProcessImageName",
            "SeCaptureSubjectContext", "SeReleaseSubjectContext",
        }
    )
)


def align(v: int, a: int = 0x1000) -> int:
    return (v + a - 1) & ~(a - 1)


def find_exec_sections(proj: karyo.Project) -> tuple[tuple[int, int], tuple[int, int], list[tuple[int, int]]]:
    """Return `(text_range, primary_vm_range, all_exec_ranges)` from PE sections."""
    exec_secs: list[tuple[str, int, int]] = []
    for sec in proj.sections:
        if "x" not in sec["perm"]:
            continue
        lo = sec["va"]
        hi = align(lo + max(sec["virtual_size"], sec["raw_size"]))
        exec_secs.append((sec["name"], lo, hi))
    if not exec_secs:
        raise RuntimeError("No executable sections found in PE image.")

    text = next(((lo, hi) for name, lo, hi in exec_secs if name == ".text"), (exec_secs[0][1], exec_secs[0][2]))
    non_text = [(lo, hi) for name, lo, hi in exec_secs if (lo, hi) != text]
    vm = max(non_text, key=lambda r: r[1] - r[0]) if non_text else text
    return text, vm, [(lo, hi) for _, lo, hi in exec_secs]


def find_driver_entry_va(proj: karyo.Project) -> int:
    """Locate real `DriverEntry` from the `GsDriverEntry` wrapper (2nd direct call/jmp before `ret`)."""
    ep = proj.entry_point
    targets: list[int] = []
    for insn in proj.disasm(ep, max_insns=24):
        mn = insn["mnemonic"]
        if mn in ("call", "jmp") and insn["direct_target"] is not None:
            targets.append(int(insn["direct_target"]))
        elif mn == "ret":
            break
    return targets[-1] if targets else ep


def classify_eac_stub(proj: karyo.Project, va: int) -> tuple[bool, bool]:
    """Return `(is_valid_eac_stub, is_vmexit_ret_stub)` for a candidate target VA."""
    insns = proj.disasm(va, max_insns=12)
    if not insns:
        return False, False
    if insns[0]["mnemonic"] == "int3":
        return False, False
    for i, ins in enumerate(insns):
        mn = ins["mnemonic"]
        if mn == "ret":
            return True, True
        if mn == "jmp" and i <= 10:
            return True, False
    return False, False


def _is_large_odd_const(op: karyo.IRValue) -> bool:
    if not op.is_const or op.const_int is None:
        return False
    u = op.const_int & MASK64
    return (u & 1) == 1 and u > 0xFFFFFFFF


def _is_hash_cmp_const(op: karyo.IRValue, image_base: int, vm_hi: int) -> bool:
    if not op.is_const or op.const_int is None:
        return False
    u = op.const_int & MASK64
    if u < 0x100000000 or u > 0xFFFFFFFFFFFF0000:
        return False
    if (image_base - 0x1000000) <= u <= (vm_hi + 0x1000000):
        return False
    return True


def fold_eac_splitmix_predicates(
    ir: karyo.LiftedIR,
    image_base: int,
    vm_hi: int,
    *,
    allow_phi_taint: bool = False,
) -> int:
    """Fold EAC's SplitMix64 hash-collision opaque predicates via Karyo's native SSA/CFG APIs.

    Soundness invariant: a `phi` is only treated as runtime-tainted when `allow_phi_taint=True`,
    the PHI is not in a small CFG loop header, it has NO constant incoming operand (preventing
    mis-folding deterministic loop counters), and ALL non-cycle incoming edges are runtime-tainted.
    """
    blocks = ir.blocks
    by_pos: dict[tuple[int, int], karyo.IRInstruction] = {}
    for bb in blocks:
        for ins in bb.insts:
            by_pos[(ins.bb_index, ins.inst_index)] = ins

    small_loop_bbs: set[str] = set()
    for comp in ir.sccs("cfg"):
        if 1 < len(comp) <= 4:
            small_loop_bbs.update(comp)
    for bb in blocks:
        if bb.name in bb.succs:
            small_loop_bbs.add(bb.name)

    induction_phis: set[str] = set()
    for bb in blocks:
        if bb.name in small_loop_bbs:
            for ins in bb.insts:
                if ins.opcode == "phi" and ins.name:
                    induction_phis.add(ins.name)

    def get_def(val: karyo.IRValue) -> karyo.IRInstruction | None:
        if val.def_bb_index is None or val.def_inst_index is None:
            return None
        return by_pos.get((val.def_bb_index, val.def_inst_index))

    memo_lshr: dict[tuple[int, int], bool] = {}

    def has_splitmix_shift(ins: karyo.IRInstruction) -> bool:
        key = (ins.bb_index, ins.inst_index)
        if key in memo_lshr:
            return memo_lshr[key]
        memo_lshr[key] = False
        res = False
        if ins.opcode == "lshr":
            if len(ins.operands) >= 2 and ins.operands[1].is_const and ins.operands[1].const_int in (32, 60):
                res = True
            elif len(ins.operands) >= 2:
                d0, d1 = get_def(ins.operands[0]), get_def(ins.operands[1])
                res = bool((d0 and has_splitmix_shift(d0)) or (d1 and has_splitmix_shift(d1)))
        elif ins.opcode in ("xor", "mul", "add", "sub", "shufflevector", "extractelement", "insertelement"):
            for op in ins.operands:
                d = get_def(op)
                if d is not None and has_splitmix_shift(d):
                    res = True
                    break
        memo_lshr[key] = res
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
                res = any((d := get_def(op)) is not None and has_splitmix_shift(d) for op in ins.operands)
        elif ins.opcode in ("xor", "add", "sub", "select", "freeze", "extractelement", "shufflevector"):
            res = any((d := get_def(op)) is not None and is_splitmix_node(d) for op in ins.operands)
        elif ins.opcode == "phi" and allow_phi_taint and ins.name not in induction_phis:
            res = any((d := get_def(op)) is not None and is_splitmix_node(d) for op in ins.operands)
        memo_sm[key] = res
        return res

    memo_taint: dict[tuple[int, int], bool] = {}

    def is_runtime_tainted(ins: karyo.IRInstruction) -> bool:
        key = (ins.bb_index, ins.inst_index)
        if key in memo_taint:
            return memo_taint[key]
        memo_taint[key] = False
        res = False
        if ins.opcode in ("load", "call", "ptrtoint", "alloca"):
            res = True
        elif ins.opcode == "phi":
            if not allow_phi_taint or ins.name in induction_phis:
                return False
            if not ins.operands or any(op.is_const for op in ins.operands):
                return False
            has_tainted_edge = False
            for op in ins.operands:
                if op.is_arg:
                    has_tainted_edge = True
                    continue
                d = get_def(op)
                if d is None:
                    return False
                dkey = (d.bb_index, d.inst_index)
                if dkey in memo_taint and not memo_taint[dkey]:
                    continue
                if not is_runtime_tainted(d):
                    return False
                has_tainted_edge = True
            res = has_tainted_edge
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

    to_fold: list[tuple[karyo.IRInstruction, bool]] = []
    for ins in by_pos.values():
        if ins.opcode != "icmp" or len(ins.operands) != 2:
            continue
        if "icmp eq i64 " in ins.text:
            fold_val = False
        elif "icmp ne i64 " in ins.text:
            fold_val = True
        else:
            continue
        op0, op1 = ins.operands
        if _is_hash_cmp_const(op1, image_base, vm_hi):
            lhs = get_def(op0)
        elif _is_hash_cmp_const(op0, image_base, vm_hi):
            lhs = get_def(op1)
        else:
            continue
        if lhs is not None and is_splitmix_node(lhs) and is_runtime_tainted(lhs):
            to_fold.append((ins, fold_val))

    folded = 0
    for ins, val in sorted(to_fold, key=lambda x: (x[0].bb_index, x[0].inst_index), reverse=True):
        if ir.fold_icmp(dataclasses.replace(ins, ir_version=ir._version), val):
            folded += 1
    return folded


def harvest_site_targets(
    proj: karyo.Project,
    res: karyo.ConcolicResult,
    text_lo: int,
    vm_hi: int,
) -> tuple[dict[int, list[int]], list[tuple[int, int, list[int]]]]:
    """Evaluate open `@karyo.jump_indirect(..., site_id)` sites via `ir.eval_boolean_cone`."""
    ir = res.ir
    by_pos: dict[tuple[int, int], karyo.IRInstruction] = {}
    ji_insts: list[karyo.IRInstruction] = []
    for bb in ir.blocks:
        for ins in bb.insts:
            by_pos[(ins.bb_index, ins.inst_index)] = ins
            if ins.is_karyo_indirect_br() and ins.callee == "karyo.jump_indirect":
                ji_insts.append(ins)

    open_sites = {s.site_id: s for s in res.jump_indirect_sites}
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
        if open_sites and site_id not in open_sites:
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
            site_targets[site_id] = sorted(set(site_targets.get(site_id, [])) | set(valid))
            if ret_stubs:
                vmexit_hits.append((site_id, from_va, ret_stubs))

    return site_targets, vmexit_hits


def _build_synthetic_pe(dll_name: str, export_names: tuple[str, ...]) -> bytes:
    """Build a minimal PE32+ image with an ASCII-sorted Export Directory for Unicorn probing."""
    n = len(export_names)
    pe = bytearray(0x8000)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)
    pe[0x80:0x84] = b"PE\x00\x00"
    struct.pack_into("<H", pe, 0x84, 0x8664)
    struct.pack_into("<H", pe, 0x86, 1)
    struct.pack_into("<H", pe, 0x94, 0xF0)
    struct.pack_into("<H", pe, 0x98, 0x20B)
    struct.pack_into("<I", pe, 0x98 + 0x38, len(pe))
    struct.pack_into("<I", pe, 0x98 + 0x6C, 16)
    struct.pack_into("<II", pe, 0x108, 0x200, 0x6000)

    funcs_rva, names_rva, ords_rva, str_off = 0x300, 0x900, 0xF00, 0x1300
    dll_bytes = dll_name.encode("ascii") + b"\x00"
    struct.pack_into("<I", pe, 0x200 + 0x0C, str_off)
    pe[str_off : str_off + len(dll_bytes)] = dll_bytes
    str_off = align(str_off + len(dll_bytes), 16)

    struct.pack_into("<I", pe, 0x200 + 0x10, 1)
    struct.pack_into("<I", pe, 0x200 + 0x14, n)
    struct.pack_into("<I", pe, 0x200 + 0x18, n)
    struct.pack_into("<I", pe, 0x200 + 0x1C, funcs_rva)
    struct.pack_into("<I", pe, 0x200 + 0x20, names_rva)
    struct.pack_into("<I", pe, 0x200 + 0x24, ords_rva)

    for i, name in enumerate(export_names):
        struct.pack_into("<I", pe, funcs_rva + i * 4, 0x2000 + i)
        struct.pack_into("<I", pe, names_rva + i * 4, str_off)
        struct.pack_into("<H", pe, ords_rva + i * 2, i)
        nb = name.encode("ascii") + b"\x00"
        pe[str_off : str_off + len(nb)] = nb
        str_off += len(nb)
    return bytes(pe)


def _trace_addr_base_offset(
    op: karyo.IRValue,
    by_pos: dict[tuple[int, int], karyo.IRInstruction],
) -> tuple[tuple[int, int] | str, int] | None:
    if op.is_const and op.const_int is not None:
        return ("__const__", int(op.const_int) & MASK64)
    if op.def_bb_index is None or op.def_inst_index is None:
        return (op.name, 0) if op.name else None
    key = (op.def_bb_index, op.def_inst_index)
    ins = by_pos.get(key)
    if ins is None:
        return (key, 0)
    if ins.opcode == "inttoptr" and ins.operands:
        return _trace_addr_base_offset(ins.operands[0], by_pos)
    if ins.opcode == "add" and len(ins.operands) == 2:
        a, b = ins.operands
        if b.is_const and b.const_int is not None:
            sub = _trace_addr_base_offset(a, by_pos)
            if sub is not None:
                return (sub[0], sub[1] + int(b.const_int))
        if a.is_const and a.const_int is not None:
            sub = _trace_addr_base_offset(b, by_pos)
            if sub is not None:
                return (sub[0], sub[1] + int(a.const_int))
    return (key, 0)


def _store_value_bytes(
    ins: karyo.IRInstruction,
    by_pos: dict[tuple[int, int], karyo.IRInstruction],
    ov: karyo.OverlayMap,
) -> bytes | None:
    if not ins.operands:
        return None
    m_ty = re.match(r"^\s*store\s+i(\d+)\s+([^,]+),", ins.text)
    if not m_ty:
        return None
    bw = int(m_ty.group(1))
    if bw not in (8, 16, 32, 64, 128):
        return None
    nbytes = bw // 8
    raw_val = m_ty.group(2).strip()
    if raw_val.lstrip("-").isdigit():
        return (int(raw_val) & ((1 << bw) - 1)).to_bytes(nbytes, "little")
    val_op = ins.operands[0]
    if val_op.def_bb_index is not None and val_op.def_inst_index is not None:
        def_ins = by_pos.get((val_op.def_bb_index, val_op.def_inst_index))
        if def_ins is not None and def_ins.opcode == "load" and def_ins.operands:
            addr_info = _trace_addr_base_offset(def_ins.operands[0], by_pos)
            if addr_info is not None and addr_info[0] == "__const__":
                try:
                    data = ov.read(addr_info[1], nbytes)
                    if data is not None and len(data) == nbytes:
                        return bytes(data)
                except Exception:
                    return None
    return None


def resolve_eac_api_hashes(
    proj: karyo.Project,
    ir: karyo.LiftedIR,
) -> list[tuple[str, int, str]]:
    """Resolve 20-byte keyed API-hash lookups via `proj.emulate(..., input_case=...)` and rewrite via native IAT verb."""
    blocks = ir.blocks
    by_pos = {(ins.bb_index, ins.inst_index): ins for bb in blocks for ins in bb.insts}

    ov = proj.overlay
    fake_pe = _build_synthetic_pe("ntoskrnl.exe", NTOSKRNL_EXPORTS)
    fake_mod = 0x70000000
    n_exports = len(NTOSKRNL_EXPORTS)

    emu_cache: dict[tuple[int, bytes, int], str | None] = {}
    replacements: list[tuple[karyo.IRInstruction, str]] = []
    resolved_hits: list[tuple[str, int, str]] = []

    for bb in blocks:
        mem_bytes: dict[tuple[tuple[int, int] | str, int], int] = {}
        for ins in bb.insts:
            if ins.opcode == "store" and len(ins.operands) >= 2:
                addr_info = _trace_addr_base_offset(ins.operands[1], by_pos)
                data = _store_value_bytes(ins, by_pos, ov)
                if addr_info is not None and data is not None:
                    base_key, off = addr_info
                    for i, b in enumerate(data):
                        mem_bytes[(base_key, off + i)] = b
                continue

            if ins.opcode != "call" or not ins.callee or not ins.name:
                continue
            m_sub = re.match(r"^sub_([0-9a-fA-F]+)$", ins.callee)
            if not m_sub or len(ins.operands) < 3:
                continue
            key_op = ins.operands[1]
            if not key_op.is_const or key_op.const_int is None:
                continue
            key_u64 = int(key_op.const_int) & MASK64
            if key_u64 <= 0xFFFFFFFF:
                continue

            buf_info = _trace_addr_base_offset(ins.operands[0], by_pos)
            if buf_info is None:
                continue
            base_key, base_off = buf_info
            if not all((base_key, base_off + i) in mem_bytes for i in range(20)):
                continue
            blob20 = bytes(mem_bytes[(base_key, base_off + i)] for i in range(20))
            resolver_va = int(m_sub.group(1), 16)

            cache_key = (resolver_va, blob20, key_u64)
            if cache_key not in emu_cache:
                ic = karyo.InputCase(
                    args=[blob20 + b"\x00" * 44, key_u64, fake_mod, 0],
                    mem={fake_mod: fake_pe},
                )
                try:
                    emu = proj.emulate(
                        resolver_va,
                        input_case=ic,
                        map_teb_peb=True,
                        stub_iat=True,
                        record_trace=False,
                        max_insns=5_000_000,
                    )
                    rax = emu.final_regs.get("rax", 0)
                    if emu.halted_cleanly and (fake_mod + 0x2000) <= rax < (fake_mod + 0x2000 + n_exports):
                        emu_cache[cache_key] = NTOSKRNL_EXPORTS[rax - (fake_mod + 0x2000)]
                    else:
                        emu_cache[cache_key] = None
                except Exception:
                    emu_cache[cache_key] = None

            api_name = emu_cache[cache_key]
            if api_name is not None:
                replacements.append((ins, api_name))
                resolved_hits.append((ins.name, resolver_va, api_name))

    if not replacements:
        return []

    for ins, api_name in sorted(replacements, key=lambda x: (x[0].bb_index, x[0].inst_index), reverse=True):
        ir.replace_call_with_iat(dataclasses.replace(ins, ir_version=ir._version), api_name)
    ir.run_passes("function(instcombine<no-verify-fixpoint>,dce)")
    return resolved_hits


def main() -> None:
    sys.setrecursionlimit(20000)
    parser = argparse.ArgumentParser(
        description="EasyAntiCheat (EAC) x64 DriverEntry devirtualizer built on Karyo's native APIs."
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
    print(f"[*] Creating fast single-target Karyo workspace at {ws_path} for {binary_path.name}...")
    proj = karyo.create(binary_path, ws_path, discover_functions=False)

    (text_lo, text_hi), (vm_lo, vm_hi), all_exec = find_exec_sections(proj)
    entry_va = args.func if args.func is not None else find_driver_entry_va(proj)
    print(f"    Target func:   {entry_va:#x} ({time.perf_counter() - t0:.2f}s startup)")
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
        is_sub = bool(
            insns
            and insns[0]["mnemonic"] == "jmp"
            and insns[0]["direct_target"] is not None
            and vm_lo <= insns[0]["direct_target"] < vm_hi
        )
        sub_cache[va] = is_sub
        return is_sub

    def call_boundary_fn(_state, target_va: int):
        return (f"sub_{target_va:x}", 4) if is_external_sub(target_va) else None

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
        opt_pipeline="cleanup_split_phis,function(early-cse,instcombine<no-verify-fixpoint>,adce,simplifycfg)",
    )

    scalar_opt = (
        "function(simplifycfg),forward_alloca_loads,"
        "function(scalarizer,sroa,early-cse,sccp,gvn,correlated-propagation,"
        "jump-threading,instcombine<no-verify-fixpoint>,dse,adce,simplifycfg)"
    )

    res: karyo.ConcolicResult | None = None
    next_site_targets: dict[int, list[int]] | None = None
    prev_sig: tuple[int, int, tuple[tuple[int, tuple[int, ...]], ...]] | None = None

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

            res.ir.run_passes("mba_simplify,function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg)")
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
            for rs in res.ret_sites:
                if rs.outcome != "internal_ret":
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
                    tv_s = f" two_vals={tuple(hex(v) for v in s.two_vals)}" if s.two_vals else ""
                    print(
                        f"    [open] site={s.site_id} from={s.from_va:#x} kind={s.target_kind}{tv_s} "
                        f"expr={s.target_expr_preview[:90]}"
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
            cur_sig = (len(ir_lines), open_sites, from_sig)
            if cur_sig == prev_sig:
                print("    Converged (plateau reached); stopping.")
                break
            prev_sig = cur_sig
            next_site_targets = site_targets

        assert res is not None
        # Final O3 + SplitMix64 + native overlapping-alloca splitting + MBA + bounded CoBRA + API IAT resolution
        res.ir.run_passes("default<O3>,function(scalarizer,instcombine<no-verify-fixpoint>,early-cse,dce,simplifycfg)")
        for _ in range(3):
            if fold_eac_splitmix_predicates(res.ir, proj.image_base, vm_hi, allow_phi_taint=True) == 0:
                break
            res.ir.run_passes(scalar_opt)

        res.ir.run_passes("cleanup_split_phis,partial_reg_cleanup")
        n_split = res.ir.split_overlapping_allocas()
        if n_split:
            print(f"    [+] Split {n_split} overlapping i128/<2 x i64> alloca op(s) -> SROA")
            res.ir.run_passes(scalar_opt)

        for _ in range(2):
            res.ir.run_passes("mba_simplify,function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg)")
        if res.ir.prune_covered_switches():
            res.ir.run_passes("function(simplifycfg,adce,dce)")

        n_cobra = res.ir.cobra_simplify(verify_z3=True, max_vars=4, min_ast_size=5, total_timeout_ms=5000, max_exprs=200)
        if n_cobra:
            print(f"    [+] CoBRA simplified {n_cobra} MBA root(s)")
            res.ir.run_passes("function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg)")

        n_canon = res.ir.canonicalize_constant_calls([(text_lo, vm_hi)])
        if n_canon:
            print(f"    [+] Canonicalized {n_canon} constant-folded inttoptr call(s) to @sub_*")

        resolved_api_hits = resolve_eac_api_hashes(proj, res.ir)
        resolved_apis = sorted({api for _, _, api in resolved_api_hits})
        if resolved_api_hits:
            print(f"    [+] Resolved {len(resolved_api_hits)} dynamic API hash call(s) via Unicorn:")
            for ssa_name, rva, api_name in resolved_api_hits:
                print(f"        {ssa_name} = sub_{rva:x}(...) -> ntoskrnl.exe!{api_name} (@__karyo_iat_{api_name})")
            res.ir.run_passes("mba_simplify,function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg)")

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
        add_imports = {"ntoskrnl.exe": resolved_apis} if resolved_apis else None
        rep = proj.patch_binary(out_pe, [res.ir], add_imports=add_imports)
        print(
            f"[+] Patched PE written to {out_pe} "
            f"(.karyo @ {rep.karyo_section_va:#x}, {rep.karyo_section_size} bytes"
            + (f", added imports: {', '.join(resolved_apis)}" if resolved_apis else "")
            + ")"
        )

    print(f"[*] Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
