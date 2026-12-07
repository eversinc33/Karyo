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
            "ZwRenameKey", "ZwNotifyChangeKey", "ZwRestoreKey", "ZwSaveKey", "ZwLoadKey",
            "ZwUnloadKey", "ZwReplaceKey", "ZwQueryMultipleValueKey", "ZwSetInformationKey",
            "NtDeleteKey", "NtDeleteValueKey", "NtFlushKey", "NtEnumerateKey",
            "NtEnumerateValueKey", "NtQueryKey", "NtCreateFile", "NtOpenFile", "NtReadFile",
            "NtWriteFile", "NtQuerySystemInformation", "NtSetSystemInformation",
            "NtQueryInformationProcess", "NtDeviceIoControlFile", "NtAllocateVirtualMemory",
            "NtFreeVirtualMemory", "DbgPrint", "DbgPrintEx", "vDbgPrintEx",
            "KeBugCheck", "KeBugCheckEx", "KeDelayExecutionThread", "KeWaitForSingleObject",
            "KeWaitForMultipleObjects", "KeSetEvent", "KeResetEvent", "KeClearEvent",
            "KeInitializeEvent", "KeInitializeMutex", "KeReleaseMutex", "KeInitializeSpinLock",
            "KeAcquireSpinLockRaiseToDpc", "KeReleaseSpinLock", "KfAcquireSpinLock",
            "KfReleaseSpinLock", "KeAcquireInStackQueuedSpinLock",
            "KeReleaseInStackQueuedSpinLock", "KeAcquireGuardedMutex", "KeReleaseGuardedMutex",
            "KeInitializeGuardedMutex", "KeStackAttachProcess", "KeUnstackDetachProcess",
            "KeGetCurrentIrql", "KeRaiseIrql", "KeLowerIrql", "KeQuerySystemTime",
            "KeQuerySystemTimePrecise", "KeQueryTimeIncrement", "KeQueryTickCount",
            "KeQueryInterruptTime", "KeQueryUnbiasedInterruptTime", "KeNumberProcessors",
            "ExAcquireFastMutex", "ExReleaseFastMutex", "ExInitializeFastMutex",
            "ExAcquirePushLockExclusive", "ExReleasePushLockExclusive",
            "ExAcquirePushLockShared", "ExReleasePushLockShared",
            "ExCreateCallback", "ExNotifyCallback", "ExSystemTimeToLocalTime",
            "ExLocalTimeToSystemTime", "ExGetCurrentProcessorCounts", "ExVerifySuite",
            "ExIsProcessorFeaturePresent", "ExUuidCreate", "ExRaiseStatus",
            "IoAllocateMdl", "IoFreeMdl", "IoBuildPartialMdl", "IoBuildAsynchronousFsdRequest",
            "IoGetDeviceAttachmentBaseRef", "IoGetLowerDeviceObject",
            "IoGetAttachedDeviceReference", "IoGetTopLevelIrp", "IoSetTopLevelIrp",
            "IoRegisterDriverReinitialization", "IoRegisterBootDriverReinitialization",
            "IoRegisterPlugPlayNotification", "IoUnregisterPlugPlayNotification",
            "IoQueryDeviceDescription", "IoOpenDeviceRegistryKey", "IoGetDeviceInterfaces",
            "IoGetDeviceProperty", "IoGetDevicePropertyData", "IoSetDevicePropertyData",
            "IoAllocateWorkItem", "IoFreeWorkItem", "IoQueueWorkItem", "IoQueueWorkItemEx",
            "IoCreateNotificationEvent", "IoCreateSynchronizationEvent", "IoThreadToProcess",
            "IoGetInitialStack", "IoGetStackLimits", "IoIs32bitProcess",
            "IoDriverObjectType", "IoDeviceObjectType", "IoFileObjectType",
            "MmProbeAndLockPages", "MmUnlockPages", "MmMapLockedPagesSpecifyCache",
            "MmUnmapLockedPages", "MmGetSystemAddressForMdlSafe", "MmBuildMdlForNonPagedPool",
            "MmAllocatePagesForMdl", "MmAllocatePagesForMdlEx", "MmFreePagesFromMdl",
            "MmLockPagableDataSection", "MmUnlockPagableImageSection", "MmPageEntireDriver",
            "MmResetDriverPaging", "MmSecureVirtualMemory", "MmUnsecureVirtualMemory",
            "MmIsNonPagedSystemAddressValid", "MmGetPhysicalMemoryRanges",
            "MmGetPhysicalMemoryRangesEx", "MmGetPhysicalMemoryRangesEx2",
            "MmQuerySystemSize", "MmSectionObjectType", "MmMapViewInSystemSpace",
            "MmUnmapViewInSystemSpace", "PsGetCurrentProcess", "PsGetCurrentProcessId",
            "PsGetCurrentThread", "PsGetCurrentThreadId", "PsGetProcessId",
            "PsGetProcessInheritedFromUniqueProcessId", "PsGetProcessWow64Process",
            "PsGetProcessExitStatus", "PsGetProcessCreateTimeQuadPart",
            "PsGetProcessExitTime", "PsGetThreadId", "PsGetThreadProcess",
            "PsGetThreadProcessId", "PsGetThreadTeb", "PsIsSystemThread",
            "PsIsThreadTerminating", "PsLookupProcessThreadByCid", "PsReferencePrimaryToken",
            "PsDereferencePrimaryToken", "PsReferenceImpersonationToken",
            "PsDereferenceImpersonationToken", "PsGetVersion", "PsProcessType", "PsThreadType",
            "PsSetCreateProcessNotifyRoutineEx2", "PsSetLoadImageNotifyRoutineEx",
            "PsRemoveCreateThreadNotifyRoutine", "PsRemoveLoadImageNotifyRoutine",
            "ObReferenceObjectByHandle", "ObReferenceObjectByHandleWithTag",
            "ObReferenceObjectByPointer", "ObReferenceObjectByName", "ObOpenObjectByPointer",
            "ObOpenObjectByName", "ObQueryNameString", "ObfReferenceObject",
            "ObfDereferenceObject", "ObDereferenceObjectDeferDelete", "ObGetObjectSecurity",
            "ObReleaseObjectSecurity", "ObGetFilterVersion", "RtlCompareMemory",
            "RtlEqualMemory", "RtlCopyMemory", "RtlMoveMemory", "RtlZeroMemory",
            "RtlFillMemory", "RtlHashUnicodeString", "RtlAnsiStringToUnicodeString",
            "RtlUnicodeStringToAnsiString", "RtlFreeAnsiString", "RtlUnicodeStringToInteger",
            "RtlIntegerToUnicodeString", "RtlInt64ToUnicodeString", "RtlStringFromGUID",
            "RtlGUIDFromString", "RtlTimeToTimeFields", "RtlTimeFieldsToTime",
            "RtlSecondsSince1970ToTime", "RtlTimeToSecondsSince1970", "RtlRandomEx",
            "RtlRandom", "RtlComputeCrc32", "RtlCreateSecurityDescriptor",
            "RtlSetDaclSecurityDescriptor", "RtlLengthSecurityDescriptor",
            "RtlValidSecurityDescriptor", "RtlCreateAcl", "RtlAddAccessAllowedAce",
            "RtlLengthSid", "RtlValidSid", "RtlCopySid", "RtlEqualSid", "RtlSubAuthoritySid",
            "RtlImageNtHeader", "RtlImageDirectoryEntryToData", "RtlPcToFileHeader",
            "RtlLookupFunctionEntry", "RtlCaptureStackBackTrace", "RtlWalkFrameChain",
            "RtlQueryModuleInformation", "RtlFindExportedRoutineByName", "CmRegisterCallback",
            "CmRegisterCallbackEx", "CmUnRegisterCallback", "CmGetCallbackVersion",
            "CmSetCallbackObjectContext", "SeSinglePrivilegeCheck",
            "SeQueryAuthenticationIdToken", "SeQueryInformationToken", "SeTokenType",
            "SeTokenIsAdmin", "SeAccessCheck", "SeExports", "SeLockSubjectContext",
            "SeUnlockSubjectContext", "SeReleaseSubjectContext", "SeCaptureSubjectContextEx",
            "KdDebuggerEnabled", "KdDebuggerNotPresent", "KdDisableDebugger",
            "AuxKlibInitialize", "AuxKlibQueryModuleInformation",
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


_INVALID_STUB_MNEMONICS: frozenset[str] = frozenset({
    "int3", "int", "into", "ud2", "hlt", "cli", "sti", "in", "out",
    "insb", "insw", "insd", "outsb", "outsw", "outsd",
    "scasb", "scasw", "scasd", "scasq", "lodsb", "lodsw", "lodsd", "lodsq",
    "stosb", "stosw", "stosd", "stosq", "iret", "iretd", "iretq", "retf",
})


def classify_eac_stub(proj: karyo.Project, va: int) -> tuple[bool, bool]:
    """Return `(is_valid_eac_stub, is_vmexit_ret_stub)` for a candidate target VA."""
    insns = proj.disasm(va, max_insns=12)
    if not insns:
        return False, False
    for i, ins in enumerate(insns):
        mn = ins["mnemonic"]
        if mn in _INVALID_STUB_MNEMONICS:
            return False, False
        if mn == "ret":
            # Windows x64 DriverEntry returns via bare `ret` (never `ret imm16`).
            if ins.get("text", "ret").strip() == "ret":
                return True, True
            return False, False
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


_NARROW_SPLITMIX_CACHE: dict[tuple[str, int, int, int], tuple[int, int]] = {}
_PROBE_SPLITMIX_CACHE: dict[tuple[int, int, int], tuple[int, ...]] = {}

# Standard program constants probed against SplitMix64 hash comparisons so real
# obfuscated equality checks (`x == 0`, `x == 1`, `x == 8`, `x == 9`, NTSTATUS,
# PE magics, small offsets/chars) are NEVER misclassified as opaque predicates.
_SPLITMIX_PROBE_CONSTS: tuple[int, ...] = tuple(
    dict.fromkeys(
        list(range(0, 4096))
        + [(MASK64 - i) for i in range(1, 257)]
        + [0xC0000000 + i for i in range(1024)]
        + [0x80000000 + i for i in range(256)]
        + [0x40000000 + i for i in range(256)]
        + [1 << b for b in range(12, 64)]
        + [(1 << b) - 1 for b in range(12, 65)]
        + [0x5A4D, 0x4550, 0x020B, 0x010B, 0xFFFF, 0x10000, 0x7FFFFFFF, 0xFFFFFFFF]
    )
)


def _eac_splitmix(x: int, k: int) -> int:
    k &= MASK64
    u = (((x & MASK64) ^ k) * k) & MASK64
    v = u ^ ((u >> 32) >> (u >> 60))
    return (v * k) & MASK64


def _eac_inv_splitmix(target_u64: int, k: int) -> int:
    """Exact O(1) inverse of `_eac_splitmix(x, k) == target_u64` for odd `k`."""
    k &= MASK64
    kinv = pow(k, -1, 1 << 64)
    v = ((target_u64 & MASK64) * kinv) & MASK64
    u = v ^ ((v >> 32) >> (v >> 60))
    return (((u * kinv) & MASK64) ^ k) & MASK64


def _probe_splitmix_hits(k0: int, k1: int, target_u64: int, extra_consts: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Return matching constants `v` for `mix(v, k0) ^ mix(v, k1) == target_u64` (or `mix(v, k0)` if `k1 == 0`)."""
    k0 &= MASK64
    k1 &= MASK64
    target_u64 &= MASK64
    if k1 == 0:
        sol = _eac_inv_splitmix(target_u64, k0)
        return (sol,) if (sol in _SPLITMIX_PROBE_CONSTS or sol in extra_consts) else ()

    key = (min(k0, k1), max(k0, k1), target_u64)
    base_hits = _PROBE_SPLITMIX_CACHE.get(key)
    if base_hits is None:
        mask = MASK64
        found: list[int] = []
        for v in _SPLITMIX_PROBE_CONSTS:
            u0 = ((v ^ k0) * k0) & mask
            h0 = ((u0 ^ ((u0 >> 32) >> (u0 >> 60))) * k0) & mask
            u1 = ((v ^ k1) * k1) & mask
            h1 = ((u1 ^ ((u1 >> 32) >> (u1 >> 60))) * k1) & mask
            if (h0 ^ h1) == target_u64:
                found.append(v)
        base_hits = tuple(found)
        _PROBE_SPLITMIX_CACHE[key] = base_hits

    if not extra_consts:
        return base_hits
    extra_hits: list[int] = list(base_hits)
    seen = set(base_hits)
    mask = MASK64
    for v in extra_consts:
        v64 = v & mask
        if v64 in seen:
            continue
        u0 = ((v64 ^ k0) * k0) & mask
        h0 = ((u0 ^ ((u0 >> 32) >> (u0 >> 60))) * k0) & mask
        u1 = ((v64 ^ k1) * k1) & mask
        h1 = ((u1 ^ ((u1 >> 32) >> (u1 >> 60))) * k1) & mask
        if (h0 ^ h1) == target_u64:
            seen.add(v64)
            extra_hits.append(v64)
    return tuple(extra_hits)


def _count_narrow_splitmix_hits(dom_tag: str, dom: list[int], k0: int, k1: int, target_u64: int) -> tuple[int, int]:
    """Return `(hit_count, domain_size)` for `mix(v, k0) ^ mix(v, k1) == target_u64` (or `mix(v, k0)` if `k1 == 0`)."""
    cache_key = (dom_tag, min(k0, k1), max(k0, k1), target_u64) if k1 != 0 else (dom_tag, k0, 0, target_u64)
    cached = _NARROW_SPLITMIX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    mask = MASK64
    hits = 0
    if k1 == 0:
        for v in dom:
            u = ((v ^ k0) * k0) & mask
            w = u ^ ((u >> 32) >> (u >> 60))
            if ((w * k0) & mask) == target_u64:
                hits += 1
    else:
        for v in dom:
            u0 = ((v ^ k0) * k0) & mask
            h0 = ((u0 ^ ((u0 >> 32) >> (u0 >> 60))) * k0) & mask
            u1 = ((v ^ k1) * k1) & mask
            h1 = ((u1 ^ ((u1 >> 32) >> (u1 >> 60))) * k1) & mask
            if (h0 ^ h1) == target_u64:
                hits += 1
    res = (hits, len(dom))
    _NARROW_SPLITMIX_CACHE[cache_key] = res
    return res


def fold_eac_splitmix_predicates(
    ir: karyo.LiftedIR,
    image_base: int,
    vm_hi: int,
    *,
    allow_phi_taint: bool = False,
) -> int:
    """Fold EAC's SplitMix64 hash-collision opaque predicates via Karyo's native SSA/CFG APIs.

    Soundness invariants:
    - Never folds an obfuscated REAL program equality check (`mix(K, k0) ^ mix(K, k1) == C`
      where a standard program constant `K` like `0, 1, 8, 9`, NTSTATUS, or a reachable
      incoming PHI/select constant satisfies the hash equation).
    - For narrow-domain inputs (`zext`/`sext` from `<= 16` bits or `and` with mask `<= 0xFFFF`),
      exhaustively evaluates the exact SplitMix64 formula over every possible input value and
      folds ONLY when provably unsatisfiable (0 solutions) or tautological (all solutions).
    - Handles both direct `icmp eq/ne (mix(x,k0) ^ mix(x,k1)), C` and OR-XOR-packed
      `icmp eq/ne (or (xor sm1, C1), (xor sm2, C2), ...), 0` forms, as well as the
      32-bit-lane `or disjoint (and u, -4294967296), (xor sh, (and u, 4294967295))` lowering.
    """
    blocks = ir.blocks
    by_pos: dict[tuple[int, int], karyo.IRInstruction] = {}
    for bb in blocks:
        for ins in bb.insts:
            by_pos[(ins.bb_index, ins.inst_index)] = ins

    def get_def(val: karyo.IRValue) -> karyo.IRInstruction | None:
        if val.def_bb_index is None or val.def_inst_index is None:
            return None
        return by_pos.get((val.def_bb_index, val.def_inst_index))

    def _match_shift_term(sh_ins: karyo.IRInstruction | None, cand_u: karyo.IRInstruction) -> bool:
        if sh_ins is None or sh_ins.opcode != "lshr" or len(sh_ins.operands) != 2:
            return False
        s0, s1 = get_def(sh_ins.operands[0]), get_def(sh_ins.operands[1])
        return bool(
            s0 is not None and s0.opcode == "lshr" and len(s0.operands) == 2
            and s0.operands[1].is_const and s0.operands[1].const_int == 32
            and s1 is not None and s1.opcode == "lshr" and len(s1.operands) == 2
            and s1.operands[1].is_const and s1.operands[1].const_int == 60
            and get_def(s0.operands[0]) == cand_u and get_def(s1.operands[0]) == cand_u
        )

    def _extract_u_from_v(v_ins: karyo.IRInstruction | None) -> karyo.IRInstruction | None:
        if v_ins is None or len(v_ins.operands) != 2:
            return None
        if v_ins.opcode == "xor":
            for idx in (0, 1):
                sh_ins = get_def(v_ins.operands[idx])
                cand_u = get_def(v_ins.operands[1 - idx])
                if cand_u is not None and _match_shift_term(sh_ins, cand_u):
                    return cand_u
            return None
        # 32-bit lane lowering: or disjoint (and u, 0xffffffff00000000), (xor sh, (and u, 0xffffffff))
        if v_ins.opcode == "or":
            for idx in (0, 1):
                hi_ins = get_def(v_ins.operands[idx])
                lo_ins = get_def(v_ins.operands[1 - idx])
                if (
                    hi_ins is not None and hi_ins.opcode == "and" and len(hi_ins.operands) == 2
                    and lo_ins is not None and lo_ins.opcode == "xor" and len(lo_ins.operands) == 2
                ):
                    cand_u = None
                    for hi_i in (0, 1):
                        if hi_ins.operands[hi_i].is_const and (hi_ins.operands[hi_i].const_int & MASK64) == 0xFFFFFFFF00000000:
                            cand_u = get_def(hi_ins.operands[1 - hi_i])
                            break
                    if cand_u is None:
                        continue
                    for lo_i in (0, 1):
                        sh_ins = get_def(lo_ins.operands[lo_i])
                        lo_and = get_def(lo_ins.operands[1 - lo_i])
                        if (
                            _match_shift_term(sh_ins, cand_u)
                            and lo_and is not None and lo_and.opcode == "and" and len(lo_and.operands) == 2
                            and any(op.is_const and (op.const_int & MASK64) == 0xFFFFFFFF for op in lo_and.operands)
                            and any(get_def(op) == cand_u for op in lo_and.operands if not op.is_const)
                        ):
                            return cand_u
        return None

    def match_splitmix_call(ins: karyo.IRInstruction | None) -> tuple[karyo.IRValue, int] | None:
        """Match `mul(xor(u, lshr(lshr(u, 32), lshr(u, 60))), k)` where `u = mul(xor(x, k), k)`."""
        if ins is None or ins.opcode != "mul" or ins.bitwidth != 64 or len(ins.operands) != 2:
            return None
        if _is_large_odd_const(ins.operands[1]):
            k = ins.operands[1].const_int & MASK64
            v_ins = get_def(ins.operands[0])
        elif _is_large_odd_const(ins.operands[0]):
            k = ins.operands[0].const_int & MASK64
            v_ins = get_def(ins.operands[1])
        else:
            return None
        u_ins = _extract_u_from_v(v_ins)
        if u_ins is None or u_ins.opcode != "mul" or len(u_ins.operands) != 2:
            return None
        if u_ins.operands[1].is_const and (u_ins.operands[1].const_int & MASK64) == k:
            xk_ins = get_def(u_ins.operands[0])
        elif u_ins.operands[0].is_const and (u_ins.operands[0].const_int & MASK64) == k:
            xk_ins = get_def(u_ins.operands[1])
        else:
            return None
        if xk_ins is None or xk_ins.opcode != "xor" or len(xk_ins.operands) != 2:
            return None
        if xk_ins.operands[1].is_const and (xk_ins.operands[1].const_int & MASK64) == k:
            return (xk_ins.operands[0], k)
        if xk_ins.operands[0].is_const and (xk_ins.operands[0].const_int & MASK64) == k:
            return (xk_ins.operands[1], k)
        return None

    def match_splitmix_expr(ins: karyo.IRInstruction | None) -> tuple[karyo.IRValue, int, int] | None:
        """Match `mix(x, k0) ^ mix(x, k1)` -> `(x, k0, k1)` or `mix(x, k0)` -> `(x, k0, 0)`."""
        if ins is None:
            return None
        if ins.opcode == "xor" and len(ins.operands) == 2:
            m0 = match_splitmix_call(get_def(ins.operands[0]))
            m1 = match_splitmix_call(get_def(ins.operands[1]))
            if m0 is not None and m1 is not None:
                x0, k0 = m0
                x1, k1 = m1
                same_x = (
                    (x0.def_bb_index, x0.def_inst_index) == (x1.def_bb_index, x1.def_inst_index)
                    and (x0.def_bb_index is not None or (x0.is_arg and x1.is_arg and x0.name == x1.name))
                )
                if same_x:
                    return (x0, k0, k1)
        m = match_splitmix_call(ins)
        if m is not None:
            return (m[0], m[1], 0)
        return None

    def collect_nearby_consts(val: karyo.IRValue, max_depth: int = 4) -> tuple[int, ...]:
        """Collect constant operands reachable in PHI/select/repack inputs of `val`."""
        out: list[int] = []
        seen: set[tuple[int, int]] = set()

        def walk(v: karyo.IRValue, d: int) -> None:
            if v.is_const and v.const_int is not None:
                out.append(v.const_int & MASK64)
                return
            if d <= 0:
                return
            ins = get_def(v)
            if ins is None:
                return
            key = (ins.bb_index, ins.inst_index)
            if key in seen:
                return
            seen.add(key)
            if ins.opcode in ("phi", "select", "add", "sub", "xor", "or", "and", "mul"):
                for op in ins.operands:
                    walk(op, d - 1)

        walk(val, max_depth)
        return tuple(dict.fromkeys(out))

    def narrow_domain_values(val: karyo.IRValue) -> tuple[str, list[int]] | None:
        d = get_def(val)
        if d is None:
            return None
        if d.opcode == "zext" and d.operands and 1 <= d.operands[0].bitwidth <= 16:
            bw = d.operands[0].bitwidth
            return (f"z{bw}", list(range(1 << bw)))
        if d.opcode == "sext" and d.operands and 1 <= d.operands[0].bitwidth <= 16:
            bw = d.operands[0].bitwidth
            half = 1 << (bw - 1)
            return (f"s{bw}", [((v - (1 << bw)) & MASK64) if v >= half else v for v in range(1 << bw)])
        if d.opcode == "and" and len(d.operands) == 2:
            for op in d.operands:
                if op.is_const and op.const_int is not None:
                    m = op.const_int & MASK64
                    if m <= 0xFFFF and m.bit_count() <= 16:
                        if (m & (m + 1)) == 0:
                            return (f"a{m:x}", list(range(m + 1)))
                        return (f"a{m:x}", [v for v in range(m + 1) if (v & ~m) == 0])
        return None

    def is_nonnull_stack_addr(val: karyo.IRValue) -> bool:
        d = get_def(val)
        if d is None:
            return False
        if d.opcode == "ptrtoint":
            p = get_def(d.operands[0]) if d.operands else None
            return p is not None and p.opcode == "alloca"
        if d.opcode == "add" and len(d.operands) == 2:
            for idx in (0, 1):
                op = d.operands[idx]
                other = d.operands[1 - idx]
                if op.is_const and op.const_int is not None and abs(op.const_int) < 0x100000:
                    if is_nonnull_stack_addr(other):
                        return True
        return False

    def classify_splitmix_eq(
        lhs: karyo.IRInstruction | None,
        target_u64: int,
        depth: int = 3,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> bool | None:
        """Return `False`/`True` if `lhs == target_u64` is provably unsatisfiable/tautological, else `None`."""
        if lhs is None:
            return None
        if depth > 0 and lhs.opcode in ("phi", "select"):
            lkey = (lhs.bb_index, lhs.inst_index)
            if lkey in seen:
                return None
            nseen = seen | {lkey}
            arms = lhs.operands if lhs.opcode == "phi" else lhs.operands[1:3]
            if arms and len(arms) <= 8:
                all_false = True
                all_true = True
                saw_sm = False
                for op in arms:
                    if op.is_const and op.const_int is not None:
                        eq_c = (int(op.const_int) & MASK64) == target_u64
                        all_false = all_false and (not eq_c)
                        all_true = all_true and eq_c
                    else:
                        d_arm = get_def(op)
                        if d_arm is None:
                            return None
                        r_arm = classify_splitmix_eq(d_arm, target_u64, depth - 1, nseen)
                        if r_arm is None:
                            return None
                        saw_sm = True
                        all_false = all_false and (r_arm is False)
                        all_true = all_true and (r_arm is True)
                    if not all_false and not all_true:
                        return None
                if saw_sm:
                    if all_false:
                        return False
                    if all_true:
                        return True
            return None
        sm = match_splitmix_expr(lhs)
        if sm is None:
            return None
        x_val, k0, k1 = sm
        # 1. Exact exhaustive evaluation for narrow-domain inputs (<= 16 bits)
        #    or finite constant-domain expressions (e.g. select-trees of constants).
        dom_info = narrow_domain_values(x_val)
        if dom_info is not None:
            tag, dom = dom_info
            hits, total = _count_narrow_splitmix_hits(tag, dom, k0, k1, target_u64)
            if hits == 0:
                return False
            if hits == total:
                return True
            return None
        xd = get_def(x_val)
        if xd is not None and xd.opcode in ("select", "add", "sub", "xor", "or", "and", "mul", "zext", "sext", "trunc"):
            cone_vals = ir.eval_boolean_cone(xd, strict_01=True, max_leaves=8)
            if cone_vals:
                mask = MASK64
                hits_c = 0
                for raw_v in cone_vals:
                    v64 = int(raw_v) & mask
                    h = _eac_splitmix(v64, k0) if k1 == 0 else (_eac_splitmix(v64, k0) ^ _eac_splitmix(v64, k1))
                    if h == target_u64:
                        hits_c += 1
                if hits_c == 0:
                    return False
                if hits_c == len(cone_vals):
                    return True
                return None

        # 2. Probe standard program constants + nearby PHI/select constants.
        # If ANY candidate constant satisfies the equation, this is an obfuscated REAL
        # equality check (`x == K`), NOT a bogus opaque predicate!
        extra = collect_nearby_consts(x_val)
        hits = _probe_splitmix_hits(k0, k1, target_u64, extra_consts=extra)
        if hits:
            if hits == (0,) and is_nonnull_stack_addr(x_val):
                return False
            return None

        # 3. No standard/nearby constant solves the hash equation: genuine 64-bit bogus opaque predicate.
        # Require `x_val` to be a non-constant runtime/PHI value (or `allow_phi_taint` when rooted in PHI).
        if x_val.is_const:
            return None
        if xd is not None and xd.opcode == "phi" and not allow_phi_taint:
            return None
        return False

    def collect_or_xor_sm_leaves(
        ins: karyo.IRInstruction | None, depth: int = 6
    ) -> tuple[list[tuple[karyo.IRInstruction, int]], bool]:
        """Decompose `or(xor(sm1, C1), xor(sm2, C2), ...)` into `([(sm_i, C_i), ...], all_matched)`."""
        if ins is None or depth <= 0:
            return ([], False)
        if ins.opcode == "or" and len(ins.operands) == 2:
            l0, ok0 = collect_or_xor_sm_leaves(get_def(ins.operands[0]), depth - 1)
            l1, ok1 = collect_or_xor_sm_leaves(get_def(ins.operands[1]), depth - 1)
            return (l0 + l1, ok0 and ok1)
        if ins.opcode == "xor" and len(ins.operands) == 2:
            op0, op1 = ins.operands
            if _is_hash_cmp_const(op1, image_base, vm_hi):
                d = get_def(op0)
                if d is not None and match_splitmix_expr(d) is not None:
                    return ([(d, op1.const_int & MASK64)], True)
            elif _is_hash_cmp_const(op0, image_base, vm_hi):
                d = get_def(op1)
                if d is not None and match_splitmix_expr(d) is not None:
                    return ([(d, op0.const_int & MASK64)], True)
        return ([], False)

    to_fold: list[tuple[karyo.IRInstruction, bool]] = []
    for ins in by_pos.values():
        if ins.opcode != "icmp" or len(ins.operands) != 2:
            continue
        if "icmp eq i64 " in ins.text:
            is_eq = True
        elif "icmp ne i64 " in ins.text:
            is_eq = False
        else:
            continue
        op0, op1 = ins.operands

        # Form A: `icmp eq/ne i64 %sm, <hash_const>`
        if _is_hash_cmp_const(op1, image_base, vm_hi):
            lhs = get_def(op0)
            target_u64 = op1.const_int & MASK64
        elif _is_hash_cmp_const(op0, image_base, vm_hi):
            lhs = get_def(op1)
            target_u64 = op0.const_int & MASK64
        else:
            # Form B: `icmp eq/ne i64 (or (xor %sm1, C1), (xor %sm2, C2), ...), 0`
            zero_lhs = None
            if op1.is_const and op1.const_int == 0:
                zero_lhs = get_def(op0)
            elif op0.is_const and op0.const_int == 0:
                zero_lhs = get_def(op1)
            if zero_lhs is not None:
                leaves, _ = collect_or_xor_sm_leaves(zero_lhs)
                if leaves and any(classify_splitmix_eq(sm_ins, c_u64) is False for sm_ins, c_u64 in leaves):
                    to_fold.append((ins, not is_eq))
            continue

        if lhs is None:
            continue
        eq_res = classify_splitmix_eq(lhs, target_u64)
        if eq_res is not None:
            to_fold.append((ins, eq_res if is_eq else (not eq_res)))

    folded = ir.fold_icmps(to_fold)

    # Pass 2: Deobfuscate real 2/3-way SplitMix64 equality/inequality checks into plain `icmp eq/ne i64 %x, K`.
    if folded > 0:
        blocks = ir.blocks
        by_pos = {(ins.bb_index, ins.inst_index): ins for bb in blocks for ins in bb.insts}

    def val_key(v: karyo.IRValue) -> tuple[int | None, int | None, str]:
        if v.def_bb_index is not None and v.def_inst_index is not None:
            return (v.def_bb_index, v.def_inst_index, "")
        if v.is_arg:
            return (None, None, v.name)
        return (None, None, "")

    # Map each single SplitMix64 icmp (or `xor %icmp, true`) to `(is_eq, x_val, x_key, sig, hits_set)`.
    # Also include plain `icmp eq/ne i64 %x, K` as a verified leaf so `(sm(x)==sm(K)) & (x==K)` collapses to `x==K`,
    # and track shared-salt leaves `icmp eq/ne i64 (xor sm(x, k), %S), C` for salt-cancelling pairs.
    sm_leaf_info: dict[tuple[int, int], tuple[bool, karyo.IRValue, tuple, tuple[int, int, int], frozenset[int]]] = {}
    plain_cmp_pairs: set[tuple[tuple, int]] = set()
    salted_sm_info: dict[tuple[int, int], tuple[bool, karyo.IRValue, tuple, tuple, int, int]] = {}
    for key, ins in by_pos.items():
        if ins.opcode != "icmp" or len(ins.operands) != 2:
            continue
        if "icmp eq i64 " in ins.text:
            is_eq = True
        elif "icmp ne i64 " in ins.text:
            is_eq = False
        else:
            continue
        op0, op1 = ins.operands
        if _is_hash_cmp_const(op1, image_base, vm_hi):
            lhs = get_def(op0)
            target_u64 = op1.const_int & MASK64
        elif _is_hash_cmp_const(op0, image_base, vm_hi):
            lhs = get_def(op1)
            target_u64 = op0.const_int & MASK64
        else:
            # Plain `icmp eq/ne i64 %x, K` (small constant)
            if op1.is_const and op1.const_int is not None:
                xv, kv = op0, int(op1.const_int) & MASK64
            elif op0.is_const and op0.const_int is not None:
                xv, kv = op1, int(op0.const_int) & MASK64
            else:
                continue
            xk = val_key(xv)
            if xk != (None, None, ""):
                plain_cmp_pairs.add((xk, kv))
                sm_leaf_info[key] = (is_eq, xv, xk, (0, 0, kv), frozenset((kv,)))
            continue
        sm = match_splitmix_expr(lhs)
        if sm is not None:
            x_val, k0, k1 = sm
            xk = val_key(x_val)
            if xk == (None, None, ""):
                continue
            hits = _probe_splitmix_hits(k0, k1, target_u64, extra_consts=collect_nearby_consts(x_val))
            if hits:
                sig = (min(k0, k1), max(k0, k1), target_u64) if k1 != 0 else (k0, 0, target_u64)
                sm_leaf_info[key] = (is_eq, x_val, xk, sig, frozenset(hits))
            continue
        # Shared-salt leaf: `xor sm(x, k), %S` where `%S` is a non-constant instruction/arg
        if lhs is not None and lhs.opcode == "xor" and len(lhs.operands) == 2:
            for si in (0, 1):
                mc = match_splitmix_call(get_def(lhs.operands[si]))
                if mc is not None:
                    xv, k0 = mc
                    xk = val_key(xv)
                    sk = val_key(lhs.operands[1 - si])
                    if xk != (None, None, "") and sk != (None, None, ""):
                        salted_sm_info[key] = (is_eq, xv, xk, sk, k0, target_u64)
                        break

    # Include `xor i1 %sm_icmp, true` as negated leaf for both standard and salted SplitMix64 icmps.
    for key, ins in by_pos.items():
        if ins.opcode == "xor" and ins.bitwidth == 1 and len(ins.operands) == 2:
            a, b = ins.operands
            src = None
            if b.is_const and b.const_int == 1:
                src = get_def(a)
            elif a.is_const and a.const_int == 1:
                src = get_def(b)
            if src is not None:
                skey = (src.bb_index, src.inst_index)
                info = sm_leaf_info.get(skey)
                if info is not None:
                    is_eq, x_val, xk, sig, hits_set = info
                    sm_leaf_info[key] = (not is_eq, x_val, xk, sig, hits_set)
                sinfo = salted_sm_info.get(skey)
                if sinfo is not None:
                    is_eq, x_val, xk, sk, k0, tgt = sinfo
                    salted_sm_info[key] = (not is_eq, x_val, xk, sk, k0, tgt)

    def collect_salted_leaves(
        ins: karyo.IRInstruction | None, want_and: bool, depth: int = 5
    ) -> list[tuple[bool, karyo.IRValue, tuple, tuple, int, int]]:
        if ins is None or depth <= 0:
            return []
        key = (ins.bb_index, ins.inst_index)
        if key in salted_sm_info:
            info = salted_sm_info[key]
            return [info] if (info[0] == want_and) else []
        if want_and:
            if ins.opcode == "and" and ins.bitwidth == 1 and len(ins.operands) == 2:
                return collect_salted_leaves(get_def(ins.operands[0]), True, depth - 1) + collect_salted_leaves(
                    get_def(ins.operands[1]), True, depth - 1
                )
            if (
                ins.opcode == "select" and ins.bitwidth == 1 and len(ins.operands) == 3
                and ins.operands[2].is_const and ins.operands[2].const_int == 0
            ):
                return collect_salted_leaves(get_def(ins.operands[0]), True, depth - 1) + collect_salted_leaves(
                    get_def(ins.operands[1]), True, depth - 1
                )
        else:
            if ins.opcode == "or" and ins.bitwidth == 1 and len(ins.operands) == 2:
                return collect_salted_leaves(get_def(ins.operands[0]), False, depth - 1) + collect_salted_leaves(
                    get_def(ins.operands[1]), False, depth - 1
                )
            if (
                ins.opcode == "select" and ins.bitwidth == 1 and len(ins.operands) == 3
                and ins.operands[1].is_const and ins.operands[1].const_int == 1
            ):
                return collect_salted_leaves(get_def(ins.operands[0]), False, depth - 1) + collect_salted_leaves(
                    get_def(ins.operands[2]), False, depth - 1
                )
        return []

    def collect_bool_tree(
        ins: karyo.IRInstruction | None, want_and: bool, depth: int = 5
    ) -> list[tuple[bool, karyo.IRValue, tuple, tuple[int, int, int], frozenset[int]]] | None:
        if ins is None or depth <= 0:
            return None
        key = (ins.bb_index, ins.inst_index)
        if key in sm_leaf_info:
            info = sm_leaf_info[key]
            return [info] if (info[0] == want_and) else None
        if want_and:
            if ins.opcode == "and" and ins.bitwidth == 1 and len(ins.operands) == 2:
                l0 = collect_bool_tree(get_def(ins.operands[0]), True, depth - 1)
                l1 = collect_bool_tree(get_def(ins.operands[1]), True, depth - 1)
                return (l0 + l1) if (l0 and l1) else None
            # `select i1 %a, i1 %b, i1 false` == `and i1 %a, %b`
            if (
                ins.opcode == "select" and ins.bitwidth == 1 and len(ins.operands) == 3
                and ins.operands[2].is_const and ins.operands[2].const_int == 0
            ):
                l0 = collect_bool_tree(get_def(ins.operands[0]), True, depth - 1)
                l1 = collect_bool_tree(get_def(ins.operands[1]), True, depth - 1)
                return (l0 + l1) if (l0 and l1) else None
        else:
            if ins.opcode == "or" and ins.bitwidth == 1 and len(ins.operands) == 2:
                l0 = collect_bool_tree(get_def(ins.operands[0]), False, depth - 1)
                l1 = collect_bool_tree(get_def(ins.operands[1]), False, depth - 1)
                return (l0 + l1) if (l0 and l1) else None
            # `select i1 %a, i1 true, i1 %b` == `or i1 %a, %b`
            if (
                ins.opcode == "select" and ins.bitwidth == 1 and len(ins.operands) == 3
                and ins.operands[1].is_const and ins.operands[1].const_int == 1
            ):
                l0 = collect_bool_tree(get_def(ins.operands[0]), False, depth - 1)
                l1 = collect_bool_tree(get_def(ins.operands[2]), False, depth - 1)
                return (l0 + l1) if (l0 and l1) else None
        return None

    # Identify candidate i1 roots for rewriting, keeping only maximal trees.
    candidates: dict[tuple[int, int], tuple[karyo.IRInstruction, str, karyo.IRValue, int]] = {}
    const_i1_folds: dict[tuple[int, int], tuple[karyo.IRInstruction, int]] = {}
    child_of_candidate: set[tuple[int, int]] = set()
    user_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ukey, ins in by_pos.items():
        for op in ins.operands:
            if op.def_bb_index is not None and op.def_inst_index is not None:
                user_map.setdefault((op.def_bb_index, op.def_inst_index), []).append(ukey)

    for key, ins in by_pos.items():
        # Pattern C: OR-XOR-packed `icmp eq/ne (or (xor sm_i, C_i)...), 0`
        if ins.opcode == "icmp" and len(ins.operands) == 2 and ("icmp eq i64 " in ins.text or "icmp ne i64 " in ins.text):
            op0, op1 = ins.operands
            zero_lhs = None
            if op1.is_const and op1.const_int == 0:
                zero_lhs = get_def(op0)
            elif op0.is_const and op0.const_int == 0:
                zero_lhs = get_def(op1)
            if zero_lhs is not None:
                leaves, all_ok = collect_or_xor_sm_leaves(zero_lhs)
                if all_ok and len(leaves) >= 2:
                    common: set[int] | None = None
                    x_ref: karyo.IRValue | None = None
                    xk_ref = None
                    sigs: set[tuple[int, int, int]] = set()
                    valid_pack = True
                    for sm_ins, c_u64 in leaves:
                        sm = match_splitmix_expr(sm_ins)
                        if sm is None:
                            valid_pack = False
                            break
                        xv, k0, k1 = sm
                        xk = val_key(xv)
                        if xk == (None, None, ""):
                            valid_pack = False
                            break
                        if xk_ref is None:
                            xk_ref, x_ref = xk, xv
                        elif xk != xk_ref:
                            valid_pack = False
                            break
                        hs = set(_probe_splitmix_hits(k0, k1, c_u64))
                        common = hs if common is None else (common & hs)
                        sigs.add((min(k0, k1), max(k0, k1), c_u64) if k1 != 0 else (k0, 0, c_u64))
                    if valid_pack and x_ref is not None and common and len(common) == 1 and len(sigs) >= 2:
                        k_sol = next(iter(common))
                        pred = "eq" if "icmp eq i64 " in ins.text else "ne"
                        candidates[key] = (ins, pred, x_ref, k_sol)
                        continue
            # Single-leaf SplitMix64 icmp that shares `(x_key, K)` with an existing plain `icmp eq/ne %x, K`:
            if key in sm_leaf_info:
                is_eq, xv, xk, sig, hs = sm_leaf_info[key]
                if sig[0] != 0 and len(hs) == 1:
                    k_sol = next(iter(hs))
                    if (xk, k_sol) in plain_cmp_pairs:
                        candidates[key] = (ins, "eq" if is_eq else "ne", xv, k_sol)
            continue

        # Patterns A & B: `and`/`or`/`select` over 2/3 SplitMix64 (or SplitMix64 + plain) icmps,
        # plus shared-salt XOR-cancelling pairs `(sm(x,k1)^S==C1) & (sm(x,k2)^S==C2)`.
        if ins.bitwidth != 1 or ins.opcode not in ("and", "or", "select"):
            continue
        matched_ab = False
        for want_and in (True, False):
            tree = collect_bool_tree(ins, want_and)
            if not tree or len(tree) < 2:
                continue
            xk0 = tree[0][2]
            if any(t[2] != xk0 for t in tree):
                continue
            sigs = {t[3] for t in tree}
            if len(sigs) < 2 or not any(s[0] != 0 for s in sigs):
                continue
            common_hits = set(tree[0][4])
            for t in tree[1:]:
                common_hits &= t[4]
            if len(common_hits) == 1:
                k_sol = next(iter(common_hits))
                candidates[key] = (ins, "eq" if want_and else "ne", tree[0][1], k_sol)
                matched_ab = True
                break
        if matched_ab:
            continue
        # Check shared-salt XOR-cancelling pairs inside `and`/`or`/`select`
        for want_and in (True, False):
            sleaves = collect_salted_leaves(ins, want_and)
            if len(sleaves) < 2:
                continue
            by_xs: dict[tuple[tuple, tuple], list[tuple[karyo.IRValue, int, int]]] = {}
            for _, xv, xk, sk, k0, tgt in sleaves:
                by_xs.setdefault((xk, sk), []).append((xv, k0, tgt))
            for (xk, _sk), grp in by_xs.items():
                if len(grp) < 2:
                    continue
                xv0, k_a, c_a = grp[0]
                for _, k_b, c_b in grp[1:]:
                    if k_a == k_b:
                        continue
                    hits_s = _probe_splitmix_hits(k_a, k_b, c_a ^ c_b, extra_consts=collect_nearby_consts(xv0))
                    if not hits_s:
                        # Provably contradictory conjunction (`false`) or tautological disjunction (`true`)
                        const_i1_folds[key] = (ins, 0 if want_and else 1)
                        break
                    if len(hits_s) == 1 and len(sleaves) == len(grp):
                        candidates[key] = (ins, "eq" if want_and else "ne", xv0, hits_s[0])
                        break
                if key in const_i1_folds or key in candidates:
                    break

    # Skip sub-trees whose users are ALL also in `candidates` or `const_i1_folds`.
    all_rw_keys = set(candidates.keys()) | set(const_i1_folds.keys())
    for key in list(candidates):
        users = user_map.get(key, [])
        if users and all(u in all_rw_keys for u in users):
            child_of_candidate.add(key)

    const_folded = 0
    for key in sorted(const_i1_folds.keys(), reverse=True):
        users = user_map.get(key, [])
        if users and all(u in const_i1_folds for u in users):
            continue
        ins_f, cval = const_i1_folds[key]
        if ir.replace_uses_with_const(dataclasses.replace(ins_f, ir_version=ir._version), cval, erase=False):
            const_folded += 1
    to_rewrite = [rw for key, rw in candidates.items() if key not in child_of_candidate and key not in const_i1_folds]
    if to_rewrite and const_folded > 0:
        ver = ir._version
        to_rewrite = [
            (
                dataclasses.replace(t_ins, ir_version=ver),
                pred,
                dataclasses.replace(lhs, ir_version=ver) if isinstance(lhs, karyo.IRInstruction) else lhs,
                k_sol,
            )
            for t_ins, pred, lhs, k_sol in to_rewrite
        ]
    rewritten = ir.replace_with_icmps(to_rewrite) if to_rewrite else 0
    return folded + rewritten + const_folded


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

    def eval_target_vals(op: karyo.IRValue, depth: int = 4, seen: set[tuple[int, int]] | None = None) -> list[int] | None:
        if op.is_const and op.const_int is not None:
            return [int(op.const_int) & MASK64]
        if op.def_bb_index is None or op.def_inst_index is None:
            return None
        key = (op.def_bb_index, op.def_inst_index)
        def_ins = by_pos.get(key)
        if def_ins is None:
            return None
        cone = ir.eval_boolean_cone(def_ins, strict_01=True, max_leaves=14)
        if cone:
            return [int(v) & MASK64 for v in cone]
        if depth <= 0:
            return None
        if seen is None:
            seen = set()
        if key in seen:
            return None
        next_seen = seen | {key}
        if def_ins.opcode == "phi" and def_ins.operands:
            out: list[int] = []
            for inc in def_ins.operands:
                sub = eval_target_vals(inc, depth - 1, next_seen)
                if not sub:
                    return None
                out.extend(sub)
            return sorted(set(out))
        if def_ins.opcode in ("add", "sub") and len(def_ins.operands) == 2:
            a, b = def_ins.operands
            if b.is_const and b.const_int is not None:
                sub = eval_target_vals(a, depth - 1, next_seen)
                if sub:
                    c = int(b.const_int) & MASK64
                    return sorted({((v + c) if def_ins.opcode == "add" else (v - c)) & MASK64 for v in sub})
            elif def_ins.opcode == "add" and a.is_const and a.const_int is not None:
                sub = eval_target_vals(b, depth - 1, next_seen)
                if sub:
                    c = int(a.const_int) & MASK64
                    return sorted({(v + c) & MASK64 for v in sub})
        return None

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

        raw_vals = eval_target_vals(tgt_op)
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


def _build_synthetic_pe(dll_name: str, export_names: tuple[str, ...]) -> tuple[bytes, int]:
    """Build a minimal PE32+ image with an ASCII-sorted Export Directory for Unicorn probing."""
    n = len(export_names)
    funcs_rva = 0x300
    names_rva = align(funcs_rva + n * 4, 16)
    ords_rva = align(names_rva + n * 4, 16)
    str_start = align(ords_rva + n * 2, 16)
    dll_bytes = dll_name.encode("ascii") + b"\x00"
    str_size = align(len(dll_bytes), 16) + sum(len(nm) + 1 for nm in export_names)
    export_end = align(str_start + str_size, 0x1000)
    stub_rva = export_end
    pe_size = align(stub_rva + max(0x1000, n + 0x100), 0x1000)

    pe = bytearray(pe_size)
    pe[0:2] = b"MZ"
    struct.pack_into("<I", pe, 0x3C, 0x80)
    pe[0x80:0x84] = b"PE\x00\x00"
    struct.pack_into("<H", pe, 0x84, 0x8664)
    struct.pack_into("<H", pe, 0x86, 1)
    struct.pack_into("<H", pe, 0x94, 0xF0)
    struct.pack_into("<H", pe, 0x98, 0x20B)
    struct.pack_into("<I", pe, 0x98 + 0x38, len(pe))
    struct.pack_into("<I", pe, 0x98 + 0x6C, 16)
    struct.pack_into("<II", pe, 0x108, 0x200, export_end - 0x200)

    str_off = str_start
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
        struct.pack_into("<I", pe, funcs_rva + i * 4, stub_rva + i)
        struct.pack_into("<I", pe, names_rva + i * 4, str_off)
        struct.pack_into("<H", pe, ords_rva + i * 2, i)
        nb = name.encode("ascii") + b"\x00"
        pe[str_off : str_off + len(nb)] = nb
        str_off += len(nb)
    return bytes(pe), stub_rva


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
    if (ins.opcode == "add" or (ins.opcode == "or" and "or disjoint " in ins.text)) and len(ins.operands) == 2:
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
    fake_pe, stub_rva = _build_synthetic_pe("ntoskrnl.exe", NTOSKRNL_EXPORTS)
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
                    if emu.halted_cleanly and (fake_mod + stub_rva) <= rax < (fake_mod + stub_rva + n_exports):
                        emu_cache[cache_key] = NTOSKRNL_EXPORTS[rax - (fake_mod + stub_rva)]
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
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "devirt.sys",
        help="Path to write patched .sys PE (default: devirt.sys next to script)",
    )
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
        symbolic_store_invalidates_stack=False,
        resolve_indirect_finite_domain=False,
    )

    scalar_opt = (
        "function(simplifycfg),forward_alloca_loads,"
        "function(scalarizer,sroa,early-cse,sccp,gvn,correlated-propagation,"
        "jump-threading,instcombine<no-verify-fixpoint>,dse,adce,simplifycfg)"
    )

    res: karyo.ConcolicResult | None = None
    next_site_targets: dict[int, list[int]] | None = None
    next_dead_sites: set[int] = set()
    prev_sig: tuple[int, int, int, tuple[tuple[int, tuple[int, ...]], ...]] | None = None

    with proj.experiment("eac_devirt") as exp:
        for rnd in range(max(1, args.resolve_rounds)):
            t_rnd = time.perf_counter()
            t_exp0 = time.perf_counter()
            if res is None:
                res = proj.explore_concolic(cfg)
            else:
                res = proj.explore_concolic(
                    cfg,
                    resume_from=res,
                    site_targets=next_site_targets,
                    prune_dead_sites=next_dead_sites or None,
                )
            t_exp = time.perf_counter() - t_exp0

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

            res.ir.run_passes(
                "forward_alloca_loads,mba_simplify,branch_cond_prop,finite_set_prop,"
                "function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg),"
                "forward_alloca_loads,branch_cond_prop,function(instcombine<no-verify-fixpoint>,dce,simplifycfg)"
            )
            pruned = res.ir.prune_covered_switches()
            if pruned:
                res.ir.run_passes(
                    "mba_simplify,branch_cond_prop,finite_set_prop,"
                    + scalar_opt
                    + ",mba_simplify,branch_cond_prop,function(instcombine<no-verify-fixpoint>,dce,simplifycfg)"
                )
            for _ in range(2):
                f2 = fold_eac_splitmix_predicates(res.ir, proj.image_base, vm_hi, allow_phi_taint=True)
                if f2 == 0:
                    break
                f1_total += f2
                res.ir.run_passes(
                    scalar_opt
                    + ",mba_simplify,branch_cond_prop,finite_set_prop,"
                    + "function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg)"
                )
                pruned2 = res.ir.prune_covered_switches()
                if pruned2:
                    pruned += pruned2
                    res.ir.run_passes("branch_cond_prop,function(instcombine<no-verify-fixpoint>,dce,simplifycfg)")

            ok, err = res.ir.verify()
            if not ok:
                print(f"Error: LLVM IR verification failed: {err}", file=sys.stderr)
                sys.exit(1)

            ir_lines = res.ir.text.splitlines()
            open_sites = len(res.jump_indirect_sites)
            live_ir_site_ids: set[int] = set()
            live_ir_sites = 0
            for bb in res.ir.blocks:
                for ins in bb.insts:
                    if ins.is_karyo_indirect_br() and ins.callee == "karyo.jump_indirect":
                        live_ir_sites += 1
                        if len(ins.operands) >= 3 and ins.operands[2].is_const and ins.operands[2].const_int is not None:
                            live_ir_site_ids.add(int(ins.operands[2].const_int))
            dead_sites = {
                s.site_id for s in res.jump_indirect_sites
                if not s.is_tail_call and s.site_id not in live_ir_site_ids
            }
            print(
                f"[round {rnd}] {time.perf_counter() - t_rnd:.2f}s (explore={t_exp:.2f}s): "
                f"nodes={res.nodes_emitted} (live={res.unique_nodes}), vstates={res.unique_vstates}, "
                f"ext_calls={res.external_calls}, vm_exits={res.vm_exits}, fastfails={res.fastfails}, "
                f"ir_lines={len(ir_lines)}, ir_sites={live_ir_sites}/{open_sites}, "
                f"dead_sites={len(dead_sites)}, folded_sm={f0}+{f1_total}, pruned_sw={pruned}, "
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

            if live_ir_sites == 0 or rnd + 1 >= args.resolve_rounds:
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
            cur_sig = (res.nodes_emitted, len(ir_lines), open_sites, from_sig)
            if cur_sig == prev_sig:
                print("    Converged (plateau reached); stopping.")
                break
            prev_sig = cur_sig
            next_site_targets = site_targets
            next_dead_sites = dead_sites - set(site_targets.keys())

        assert res is not None
        # Final O3 + MBA + BranchCondProp + FiniteSetProp + SplitMix64 + overlapping-alloca splitting + CoBRA + IAT
        res.ir.run_passes(
            "default<O3>,mba_simplify,branch_cond_prop,finite_set_prop,"
            "function(scalarizer,instcombine<no-verify-fixpoint>,early-cse,dce,simplifycfg)"
        )
        print(f"    [*] Post-O3 IR: {len(res.ir.text.splitlines())} lines, {len(res.ir.blocks)} blocks")
        final_sm = 0
        for _ in range(3):
            n_sm = fold_eac_splitmix_predicates(res.ir, proj.image_base, vm_hi, allow_phi_taint=True)
            if n_sm == 0:
                break
            final_sm += n_sm
            res.ir.run_passes(scalar_opt)
        if final_sm:
            print(f"    [+] Post-O3 folded {final_sm} SplitMix64 predicate(s) -> {len(res.ir.text.splitlines())} lines")

        res.ir.run_passes("cleanup_split_phis,partial_reg_cleanup")
        n_split = res.ir.split_overlapping_allocas()
        if n_split:
            print(f"    [+] Split {n_split} overlapping i128/<2 x i64> alloca op(s) -> SROA")
            res.ir.run_passes(scalar_opt)

        for _ in range(2):
            res.ir.run_passes(
                "mba_simplify,branch_cond_prop,finite_set_prop,"
                "function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg)"
            )
        if res.ir.prune_covered_switches():
            res.ir.run_passes("branch_cond_prop,function(simplifycfg,adce,dce)")

        n_cobra = res.ir.cobra_simplify(verify_z3=True, max_vars=4, min_ast_size=5, total_timeout_ms=5000, max_exprs=200)
        if n_cobra:
            print(f"    [+] CoBRA simplified {n_cobra} MBA root(s)")
            res.ir.run_passes(
                "mba_simplify,branch_cond_prop,finite_set_prop,"
                "function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg)"
            )

        n_loc = res.ir.localize_stack_frame()
        if n_loc:
            print(f"    [+] Localized {n_loc} post-O3 synthetic stack reference(s)")
            res.ir.run_passes("function(instcombine<no-verify-fixpoint>,gvn,dse,adce,simplifycfg)")

        n_canon = res.ir.canonicalize_constant_calls([(text_lo, vm_hi)])
        if n_canon:
            print(f"    [+] Canonicalized {n_canon} constant-folded inttoptr call(s) to @sub_*")

        resolved_api_hits = resolve_eac_api_hashes(proj, res.ir)
        resolved_apis = sorted({api for _, _, api in resolved_api_hits})
        if resolved_api_hits:
            print(f"    [+] Resolved {len(resolved_api_hits)} dynamic API hash call(s) via Unicorn:")
            for ssa_name, rva, api_name in resolved_api_hits:
                print(f"        {ssa_name} = sub_{rva:x}(...) -> ntoskrnl.exe!{api_name} (@__karyo_iat_{api_name})")
            res.ir.run_passes(
                "mba_simplify,branch_cond_prop,localize_stack_frame,"
                "function(instcombine<no-verify-fixpoint>,gvn,sccp,dse,adce,simplifycfg)"
            )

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
