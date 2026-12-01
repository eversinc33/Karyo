# Worklog 010 — Structured IR Read/Write Verbs, 32-Bit Discovery, `__chkstk` Stack-Probe Modeling, Diagnostics, CI & Docker-First Setup

- **Date:** 2026-12-01
- **Branch:** `main`

## Summary of Changes

### 1. Function Discovery, Triage & Coverage (`2388c08`)
- Added x86/x64 prologue & direct-call (`E8 rel32`) heuristic function discovery in `src/disasm.cpp` when `.pdata` is absent (e.g. PE32 / stripped binaries), jumping PE32 discovery from 1 to 211 functions on stripped native 32-bit samples.
- Added `Project.add_function(va, name="", size_hint=0)` persisting into `state.sqlite` so manually registered / IDA-imported functions participate in `triage()`.
- Added `vas`, `min_cc`, and `section` filters to `Project.triage(...)`.
- Added `CFG.truncated` and `CFG.reachable_leaders` coverage metadata.
- Added `LiftedIR.optimize_if_smaller(...)` to keep optimization pipelines only when instruction count strictly decreases, plus `OverlayMap.read_bytes(...)` (strict `KeyError` on unmapped reads).

### 2. `!karyo.va` Provenance, Structured IR Read Bindings & Closed Mutation Verbs (`4f18b01`, `146eb07`)
- Attached per-instruction `!karyo.va` metadata during SLEIGH lifting (`src/llvm_lifter.cpp`), unwrapped constant `inttoptr` `ConstantExpr` bases during inspection, and propagated `!karyo.va` across LLVM passes (`mem2reg`, `InstCombine`, `SROA`, `GVN`) to `PHINode`s and synthesized `icmp`/`select` instructions ($\ge 95\%$ non-alloca coverage).
- Exposed read-only typed IR inspection (`LiftedIR.blocks`, `LiftedIR.instructions()`, `IRBasicBlock`, `IRInstruction`, `IRValue` with `def_bb_index`/`def_inst_index` SSA back-references and `ins.is_karyo_indirect_br()`).
- Exposed 6 invariant-preserving, SSA/addrspace-verified mutation verbs on `LiftedIR`:
  - `fold_load_const(inst, value)`
  - `fold_table_load(inst, base_va, lo, hi, overlay=None, *, require_const=False)` (lowers indexed `addrspace(1)` table loads to private `addrspace(0)` constant `[N x i8]` lookup tables)
  - `replace_uses_with_const(inst, value, *, erase=True)`
  - `erase_if_dead(inst)`
  - `replace_indirect_br(inst, cases, default_block="")` (with full `DominatorTree` PHI fixup, self-loop `&phi` handling, and duplicate case-target edge accounting)
  - `redirect_branch(inst, old_succ, new_succ)` (with PHI fixup)
- Added applicability diagnostics (`ir.count_foldable()`, `ir.count_resolvable()`), stale-handle version guards (`LiftedIR._version` / `IRInstruction.ir_version`), `None` value guards, and `OverlayMap.read(..., const_only=True)` / `read_const_bytes()`.

### 3. `__chkstk` Stack-Probe Modeling & Rich Indirect-Jump Diagnostics
- Modeled `call __chkstk; sub rsp, rax` (and `sub esp, eax`, plus explicit `LiftOptions::noop_vas`) as register-preserving stack probes in `src/llvm_lifter.cpp`.
- Extended `StackPromotionPass` (`LiftedModule::promote_stack()`) to promote dynamic indexed local stack loads and stores (`[rsp + rcx]`) into `addrspace(0)` `@karyo_stack` while preserving `!karyo.va` metadata.
- Added structured per-site diagnostics (`IndirectSiteDiagnostic`: `status`, `candidates`, `rejected_unmapped`, `complete`) to `Project::resolve_indirect_jumps` / `IndirectResolveResult.diagnostics`.

### 4. CI, Docker-First Packaging & Examples (`863b9ae`, `f2145a8`, `7ef7884`)
- Added `.github/workflows/ci.yml` (`ubuntu-24.04`, LLVM 19, cached LIEF 0.17.1 SDK, Ninja build, `ctest`, `pytest`).
- Added `Dockerfile` and `.dockerignore` with preconfigured `PYTHONPATH`, `karyo`/`karyo-cli` on `PATH`, and `WORKDIR /work` for persistent bind-mounted `*.karyo` SQLite workspaces.
- Updated `README.md`, `skills/karyo/SKILL.md`, and added `examples/structured-ir-xor-fold/solve.py`.

## Verification
- `cmake --build build -j$(nproc)` — clean build, 0 warnings/errors.
- `ctest --test-dir build --output-on-failure` — **20/20** C++ tests passed.
- `PYTHONPATH=build/python:python pytest tests/python -v` — **39 passed, 1 skipped** (all self-contained tests pass; 1 pre-existing external-sample skip).
