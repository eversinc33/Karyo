# Worklog 008 — Phase 6.1: Fast-Path Primitives, CFF Path Specialization, Full AuraStealer Binary Patching & VMProtect 3.0.9 Devirtualization

**Date:** 2026-11-27  
**Status:** Complete (`ctest` 20/20 PASS, `pytest` 15/15 PASS, AuraStealer 117/117 VM functions devirtualized & patched `.exe` verified, VMProtect 3.0.9 `x86` `0x40c890` devirtualized to 1-block 14-insn SSA IR)

---

## 1. Summary of Subsystems & Fixes

1. **JIT Fast-Path Execution Breakpoints, PC Watchpoints & Watchpoint GPR Snapshots (`emulator.hpp`, `emulator.cpp`):**
   - Added `BreakpointHit{step, pc, regs}`, `EmulationOptions::{break_on_pcs, watch_pcs, max_bp_hits, capture_write_regs, count_insns}`, `MemWriteEvent::regs`, and `EmulationResult::bp_hits`.
   - Coalesced contiguous 4KB page intervals before `uc_mem_map` and skipped global `[1, 0]` `UC_HOOK_CODE` when `record_trace == false && !count_insns && stop_after_indirect_jumps == 0`.
   - Dropped AuraStealer `1.8.0` two-pass Unicorn VM auto-discovery from **14,960 ms** to **12.6 ms** (**1,187x speedup**).

2. **Masked / Wildcard Hex Pattern Search (`overlay.hpp`, `overlay.cpp`, `project.hpp`, `project.py`):**
   - Added `OverlayMap::find_pattern` and `proj.find_pattern(pattern, section=..., va_range=...)` supporting IDA/YARA-style `?` / `??` byte and single-nibble wildcards (`68.1 ms` across 9.4 MB `.text`).

3. **Structured Zydis Operands & Zero-Terminated `.pdata` Table (`types.hpp`, `disasm.cpp`, `pe_image.hpp`, `pe_image.cpp`):**
   - Added `OperandInfo` (`type`, `size_bits`, `access`, `reg`, `segment`, `base_reg`, `index_reg`, `scale`, `disp`, `imm`, `signed_imm`, `is_signed`) in `disasm()` / `cfg()`, and `PDataEntry{start_va, end_va, unwind_va}` (`proj.pdata_entries`) parsed up to `(0, 0, 0)` terminator.

4. **Shared-Cache `explore_concolic_batch`, Oversized P-Code Shift Semantics & VMProtect `ret` External Calls (`concolic_explorer.hpp`, `concolic_explorer.cpp`):**
   - Persisted `ConcolicExplorer` + `OverlayMap`-fingerprinted `CachedBlock` SLEIGH P-Code cache across `explore_concolic` and `explore_concolic_batch`.
   - Routed concrete non-sentinel `CPUI_RETURN` transfers through `handle_control_transfer` so VMProtect `3.x` `push ret_stub; push api_va; ret` VMEXIT calls classify as external API/helper calls without stepping into CRT.
   - Fixed Ghidra P-Code oversized shift semantics (`CPUI_INT_LEFT`, `CPUI_INT_RIGHT`, `CPUI_INT_SRIGHT` when shift `>= bitwidth`, e.g. VMP junk `shld ax, bx, 0x1e`) so LLVM `InstCombine` never folds oversized shifts into `poison`.
   - Emitted 0-argument `i32 @fn()` signatures on 32-bit x86 when `num_args == 0 && symbolic_regs.empty()`.

5. **CFF Generalization (`find_dispatchers` + `specialize_paths` / `passes.PathSpecialize`) & Boolean/NOR-NAND MBA Normalization (`llvm_lifter.hpp`, `llvm_lifter.cpp`, `passes.py`, `project.py`):**
   - Replaced black-box `unflatten_cff` / `CFFUnflatten` with composable `ir.find_dispatchers()` (`DispatcherInfo`) and `ir.specialize_paths(target_blocks=..., state_phis=..., max_iters=32)` (`passes.PathSpecialize` / `"path_specialize"`), evaluating arithmetic/`select` trees into decision trees on clean SSA before PHI demotion and cloning pure upstream merge blocks.
   - Added Pattern 4 disjoint-OR/XOR and two's-complement mask identities (`((c - y) & m) -> (((y + ~c) & m) ^ m)`) to `LiftedModule::simplify_mba()` to fold VMProtect NOR/NAND bitwise chains cleanly after `-O3`.

6. **`PEPatcher` Built-In `memcpy`/`memmove`/`memset` Stubs & End-to-End Examples (`pe_patcher.cpp`, `examples/vm-aurastealer/`, `examples/vm-vmp3/`):**
   - Added built-in `.karyo` stubs for `memcpy`, `memmove`, and `memset` (Win64 & x86 `cdecl`, handling overlapping moves) so LLVM `-O3` `LoopIdiomRecognize` COFF symbols link cleanly.
   - Validated `examples/vm-aurastealer/devirtualize.py` across all `117` VM-protected functions in AuraStealer `sample/357`, emitting a valid 10.1 MB patched PE (`35,028` bytes in `.karyo`, dead VM handler region wiped with `0xCC`) and passing `verify_by_emulation` directly on the emitted `.exe` (`458.89x` instruction reduction on `djb2hash`).
   - Built and validated `examples/vm-vmp3/devirtualize.py` on `devirtualizeme32_vmp_3.0.9_v1.exe` (`0x40c890` -> `0x4869bb` `VMENTER`), recovering a single-block 14-instruction SSA function calling `GetTickCount()`, `sub_401000(1637628, 256, 4270456, %7)`, and `MessageBoxW(0, 1637628, 4270312, 64)`.

---

## 2. Verification Commands
```bash
cmake --build build -j12
ctest --test-dir build --output-on-failure                # 20/20 passed
PYTHONPATH=build/python:python pytest tests/python -vv    # 15/15 passed
```

## 3. Exact Next Steps
- Optional Phase 7 explorations: indirect register-computed external call recovery (`call reg` where target comes from PEB export walk / API hashing) and automated handler-graph summarization for multi-VM nested virtualization.
