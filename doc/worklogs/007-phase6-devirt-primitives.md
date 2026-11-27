# Worklog 007 — Phase 6: Composable VM Analysis & Concolic Devirtualization Primitives

**Date:** 2026-11-27  
**Status:** Complete (`ctest` 20/20 PASS, `pytest` 13/13 PASS, live AuraStealer `1.8.0` verification PASS)

---

## 1. Motivation & Summary

Real-world custom virtualizers such as **AuraStealer `1.8.0 (x64-vm)`** (`1,282` randomized handlers, `11` duplicated `lock cmpxchg` thread-safe context dispatchers, per-handler rolling XOR bytecode decryption keys, `push <reg>; ret` control transfer, and VMEXIT external call + re-entry continuation stubs) demonstrated why a monolithic black-box `devirtualize_vm` pass cannot adapt across arbitrary VM architectures:
- Agents need first-class disassembly inspection (`show_disassembly`) and byte-signature scanning (`find_bytes`) to reverse-engineer `VMENTER` prologues, dispatchers, and CRT helpers (`__chkstk`, `memcpy`, `memset`).
- Agents need instrumented Unicorn watchpoints (`watch_write_ranges`) and synthetic `TEB`/`PEB` (`gs:[0x60]`, `fs:[0x30]`) to dynamically auto-discover randomized VM context slots, VIP/rolling-key offsets, and lazily relocated handler tables.
- Agents need programmable **VPC-sensitive node keying** (`NodeKey = (addr, vpc, rsp, call_ctx)`) and **VMEXIT call/re-entry boundaries** (`CallBoundarySpec`) rather than hardcoded interpreter assumptions.

In Phase 6, we cleanly removed the rigid black-box `devirtualize_vm` pass and replaced it with a composable suite of C++20 and Python VM analysis and SLEIGH-backed concolic devirtualization primitives.

---

## 2. What Was Built

1. **Inspection, Pattern Scanning & PE Loader Hardening:**
   - Added `InstructionInfo::raw_bytes` and `mem_target`, `Disassembler::format_disassembly` / `format_cfg_disassembly`, Python `proj.show_disassembly(...)` / `fn.show_disassembly(...)`, and CLI `karyo disasm <workspace> <va_or_name> [--count N] [--cfg] [--no-bytes]`.
   - Added `OverlayMap::find_bytes(...)` and `proj.find_bytes(pattern, section=..., va_range=...)` for fast signature scanning across mapped memory.
   - Filtered zero-padded trailing `RUNTIME_FUNCTION` entries in `PEImage::load_bytes` so `.pdata` function discovery only emits valid non-empty functions.

2. **Instrumented `MicroEmulator` Watchpoints & Synthetic Windows `TEB`/`PEB`:**
   - Extended `EmulationOptions` and `EmulationResult` (`include/karyo/emulator.hpp`, `src/emulator.cpp`) with `map_teb_peb` (`GS_BASE = 0x7FFDF0000000` / `FS_BASE`, `PEB.ImageBaseAddress` populated), `stack_base_override`, `watch_write_ranges` (`UC_HOOK_MEM_WRITE` recording `MemWriteEvent{step, pc, addr, size, value}`), `max_write_events`, and `stop_after_indirect_jumps`.

3. **Generalized Arena Promotion, Split-PHI Cleanup & Hardware Intrinsic COFF Lowering:**
   - Removed legacy `LiftedModule::devirtualize_vm`, `"vm_devirt"`, `passes.VMDevirt`, `passes.DEOBF_VM_PIPELINE`, and CLI `karyo devirt`.
   - Generalized `promote_vm_context` into `LiftedModule::promote_memory_arena(base_va, size, name, zero_init)` (`ir.promote_memory_arena(...)`) supporting multiple disjoint arenas (`%vmctx`, `%karyo_cstack`).
   - Added `LiftedModule::cleanup_split_phis()` (`passes.CleanupSplitPhis` / `"cleanup_split_phis"`) to collapse split 32/64-bit bitmasked `PHINode`s and `SelectInst`s left after `SROA` on x86-64 partial register writes.
   - Extended `fold_overlay_constants` to fold `i128`, `float`, and `double` constant overlay loads.
   - Lowered `cpuid`, `rdtsc`, and `rdtscp` (`@karyo.x86.cpuid`, `@karyo.x86.rdtsc`) to real `llvm::InlineAsm` in `emit_coff_object()` while preserving x86 segment address spaces `addrspace(256)` (`gs:`) and `addrspace(257)` (`fs:`).
   - Added `wipe_ranges` (`0xCC` dead-VM wiping prior to detour emission) to `PEPatcher` and `proj.patch_binary(...)`.

4. **SLEIGH-Backed VPC-Sensitive Concolic Explorer (`ConcolicExplorer`):**
   - Built `include/karyo/concolic_explorer.hpp` and `src/concolic_explorer.cpp` directly on Karyo's Ghidra SLEIGH P-Code translator (with `00 00` zero-sled and privileged/trap instruction guards and per-VA P-Code block caching).
   - Implemented `SymMemOverlay` (Copy-on-Write 256-byte pages tracking `kAbsent`, `kCleanSym`, `kDirtySym`, and concrete `0..255` bytes with sound abstract join / `TOP` widening on loops) and 128-bit `APInt` concrete/symbolic GPR + XMM tracking.
   - Implemented declarative C++ `StateExpr` (`const`, `reg`, `mem`, `add/sub/and/or/xor/shl/lshr`), `NodeKeySpec` (`vpc_expr`, `track_rsp_in_ranges`, `hash_tos_in_vm_ranges` for `push;ret` dispatch, `key_exprs` for rolling decryption keys, bounded `[RSP .. RSP+0xD0]` dispatcher stack hashing, plus optional Python `custom_key_fn`), and `CallBoundarySpec` (IAT imports, native `.text` helpers, `__chkstk` stack-probe no-op, stack out-parameter flush/reload + post-SROA `%karyo_local_frame` materialization, and VMEXIT re-entry continuation).
   - Wired 3-round optimization pipeline (`SROA` + `ArenaPromotion` + `OverlayConstantFold` + optional `CoBRAMBA` + `CleanupSplit64Phis` + LLVM `O3`).

---

## 3. Verification Results

### Automated C++ & Python Test Suites
```bash
cmake --build build -j12
ctest --test-dir build --output-on-failure          # 20/20 tests passed (5.32s)
PYTHONPATH=build/python:python pytest tests/python -vv  # 13/13 tests passed (4.59s)
```
Covers:
- `Phase4VMDevirtTest.StackVMWithMBAHandlerDevirtualizesToPureNativeCode`
- `Phase6DevirtPrimitivesTest.ShowDisassemblyFindBytesAndEmulatorWatchpoints`
- `Phase6DevirtPrimitivesTest.DirectThreadedRollingKeyPushRetLoopVM`
- `test_register_table_vm_with_virtual_branch_devirtualization`
- `test_encrypted_unpacking_bytecode_vm_devirtualization`
- `test_aurastealer_style_vm_auto_discovery_custom_key_and_vmexit_call`

### Live Verification on AuraStealer `1.8.0 (x64-vm)` (`sample/357`)
Using a pure `import karyo` script (static lifting + Unicorn emulation only; never executed on host):
1. **Signature Scan (`find_bytes` & `show_disassembly`):** Located all `11` `lock cmpxchg` dispatchers in `[0x140001000, 0x140901000)` and MSVC `__chkstk` at `0x140949230`.
2. **2-Pass Watchpoint Auto-Discovery (`emulate` with `watch_write_ranges` + `map_teb_peb`):** Automatically recovered `ctx_slot0 = 0x14099787c`, `ctx_slot1 = 0x140997a1c`, `lock_off = 0x110`, `vip_off = 0xfc`, `tbl_off = 0x11c`, `rkey_off = 0x164`, and `handler_table = 0x14098aca0` (`1,282` handler entries).
3. **Concolic Devirtualization (`explore_concolic`) & Equivalence (`verify_by_emulation`):**
   - `djb2hash` (`0x140937baa`): Devirtualized in **0.15s** (`444` nodes, `89` vstates $\rightarrow$ **4 basic blocks, 19 LLVM IR instructions**, textbook `hash = hash * 33 + ch` with `5381` seed, `406`-byte COFF `.obj`). Verified bit-exact via `verify_by_emulation` across 3 string vectors with a **458.89x** instruction reduction (`126,654` VM insns $\rightarrow$ `276` native insns).
   - `cpuid_hypervisor_check` (`0x140914e48`): Devirtualized in **0.09s** (`427` nodes $\rightarrow$ **1 basic block, 2 IR instructions**, lowered `@karyo.x86.cpuid` inline-asm COFF `.obj`).
   - `mt19937_seed` (`0x14094015c`): Devirtualized in **0.10s** (`560` nodes $\rightarrow$ **3 basic blocks, 37 IR instructions** with external helper call `@__karyo_va_140945cd0` and recovered MT19937 `1812433253` / `624`-word loop).

---

## 4. Next Steps for Future Milestones
1. **Batch Multi-Function Concolic Worker Pool:** Add optional C++ thread-pool batch execution over a list of `ConcolicOptions` sharing a single read-only `OverlayMap` and pre-warmed SLEIGH block cache for whole-binary (100+ function) devirtualization in <5 seconds.
2. **Symbolic `VPC` Multi-Target Switch Expansion:** When `vpc_expr` becomes symbolic on data-dependent jump tables inside bytecode VMs, optionally invoke `Z3Engine` to enumerate bounded `VPC` targets rather than halting that branch at `@karyo.jump_indirect`.
