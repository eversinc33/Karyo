# Worklog 009 — Concolic Explorer Path-Preservation & In-Place PE Patching Hardening

**Date:** 2026-12-01  
**Branch:** `ds-aura-fix-devirt` $\rightarrow$ merged into `main`

## Summary
Reviewed and cleaned up `ds-aura-fix-devirt` to keep Karyo's core API general and VM-agnostic, fixed floating-point/x86/clobber bugs in `ConcolicExplorer`, hardened `PEPatcher` for in-place `.text` placement, `.pdata` preservation/merging, and Zydis-decoded `DIR64` base relocations, and resolved the root causes of node re-emission path collapse on complex VM-protected functions.

## Key Changes

### 1. API Hygiene & `ConcolicExplorer` Correctness (`include/karyo/concolic_explorer.hpp`, `python/karyo/project.py`, `src/python_module.cpp`, `src/concolic_explorer.cpp`)
- Removed overfitted/benchmark-specific API surface (`Project.suggest_wipe_ranges`, silent auto-wiping in `Project.patch_binary`, `NodeKeySpec.full_state_hash`, `SymMemOverlay::hash()`).
- Fixed Ghidra SLEIGH `CPUI_FLOAT_TRUNC` lowering to `ir.CreateFPToSI` (float-to-signed-integer truncation, e.g., `cvttsd2si`/`cvttss2si`), eliminating spurious external `trunc` libm calls; fixed `CPUI_FLOAT_INT2FLOAT` input width coercion and guarded all `CPUI_FLOAT_*` handlers against non-4/8-byte floats.
- Fixed 32-bit x86 `emit_indirect_call` stack argument loading (`sp_at_call + 0x04 + a * 4`).
- Bounded `clobber_pointer_memory` arena clobbers (`0x100` bytes) and clamped stack arena clobbers to `<= opts_.stack_top` so caller return addresses and adjacent VM context slots are never corrupted.

### 2. Node Re-Emission Path Preservation & Arena Zero-Init (`src/concolic_explorer.cpp`)
- **Zero-initialized arena allocas & Round-2 stack promotion:** Added `eb.CreateMemSet(ai, 0)` on `arena_allocas_` and switched Round-2 `promote_memory_arena` to `zero_init=true`, eliminating `load ptr undef -> poison -> unreachable` collapses during LLVM `-O3`.
- **Orphaned fork block cleanup & multi-fork edge join:** Tracked and erased intra-node `forkT`/`forkF` blocks on node re-emission (`node_fork_bbs_`), and joined multiple intra-node forks from the same predecessor in `incoming_edges_` instead of overwriting.
- **Dependency-guided dispatcher splitting (`NodeKey::split_id`):** Tracked exact concrete register/memory reads (`node_cf_deps_`) on dispatcher and indirect-transfer blocks (`CachedBlock::has_indirect_transfer`), routing disagreeing incoming states to fresh `split_id` nodes (and preserving `vpc_expr`/`key_exprs` under widening) so `VIP`/handler-dispatch targets are never destructively widened to symbolic.
- Removed the dual-run workaround from `examples/vm-aurastealer/devirtualize.py`.

### 3. `PEPatcher` In-Place `.text`, `.pdata` Merging, and Zydis `DIR64` Relocations (`src/pe_patcher.cpp`)
- Captured surviving original `EXCEPTION_TABLE` (`.pdata`) entries *before* wiping dead regions (handling binaries where `EXCEPTION_TABLE` resides inside a wiped range), merged them with newly compiled COFF `.pdata` entries, sorted/deduplicated by `BeginAddress`, and repointed `IMAGE_DIRECTORY_ENTRY_EXCEPTION`.
- Hardened in-place code placement into wiped executable ranges with section-name-agnostic `MEM_EXECUTE` and bounds checks (including merged `.pdata`), falling back to `.karyo` only when no wipe range fits.
- Replaced raw byte scanning with Zydis instruction decoding restricted to COFF `IMAGE_SCN_CNT_CODE` sections to emit exact `DIR64` base relocations for `mov r64, imm64` image addresses whenever the PE is relocatable (`!RELOCS_STRIPPED && (DYNAMIC_BASE || has_relocations)`).
- Removed dead `trunc`/`truncf` stubs and reverted silent `karyo.pcode.*` swallowing.

## Verification
- **C++ Unit/Integration Tests:** `ctest --test-dir build --output-on-failure` — **20/20 passed (`100%`)**.
- **Python E2E Tests:** `PYTHONPATH=build/python:python pytest tests/python -v` — **15/15 passed (`100%`)**.
- **VMProtect 3.0.9 (`examples/vm-vmp3/devirtualize.py`):** Passed with exact `block_count=1, insn_count=15, alloca_count=0, load_count=0, store_count=0`.
- **AuraStealer (`357`, 119 VM functions $\rightarrow$ `vm.patched.exe`):**
  - All **119/119** functions devirtualized, IR-verified, and patched **in-place into `.text` at `0x140001000`** (`311,784` bytes, no `.karyo` section).
  - `IMAGE_DIRECTORY_ENTRY_EXCEPTION` repointed to RVA `0x497bc` with **1,241 strictly sorted, valid `.pdata` entries** (`0` `0xCC`-corrupted entries).
  - **292/292** `movabs` image-address immediates covered by `DIR64` base relocations in `.reloc`.
  - Key complex functions recovered (vs prior collapsed stubs): `0x140930f5c` (`2B` $\rightarrow$ `5,049B`), `0x140933584` (`24B` $\rightarrow$ `13,681B`), `0x140940a48` (`24B` $\rightarrow$ `41,074B`).
  - `djb2` (`0x140937baa`) `verify_by_emulation` against `vm.patched.exe`: **3/3 passed (`458.89x` speedup)**.
