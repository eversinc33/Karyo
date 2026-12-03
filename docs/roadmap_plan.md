# Karyo Hardening & Evolution Plan (Phases A–H)

Unified execution plan synthesizing:
- [bug_report_01.md](bug_report_01.md) — Codebase audit findings (40 Critical, 46 High)
- [proposal_01.md](proposal_01.md) — Agent-ergonomic devirtualization & custom-pass primitives
- [improvements.md](improvements.md) — Non-bugfix architectural, performance, capability, and ergonomics improvements

---

## Phase A — P0 Memory Safety, Crashes & Hangs
**Goal:** Eliminate all immediate stack/heap buffer overflows, UAFs, data races, infinite loops, and path traversal bugs.

- [emulator.cpp](../src/emulator.cpp): Fix 4-byte stack buffer overflow on x86-32 in `read_all_gprs` (`uint64_t fs_b` for `UC_X86_REG_FS_BASE`).
- [python_module.cpp](../src/python_module.cpp): Fix `PyArg_ParseTuple` `"K"` into `unsigned long` stack overflow (`py_project_verify_by_emulation`, `py_module_specialize_paths`); fix `ConcolicStateProxy` (`kStateViewCap`) UAF via explicit invalidation box; guard GIL-released `explore_concolic_batch` with a mutex in `Project`/`Workspace`.
- [concolic_explorer.cpp](../src/concolic_explorer.cpp): Fix `resolve_reg_compact_off` heap buffer overflow & `YMM`/`XMM` aliasing; bound symbolic intra-instruction P-Code loops (`REP*` backward `CPUI_CBRANCH`) to prevent infinite DFS/OOM.
- [llvm_lifter.cpp](../src/llvm_lifter.cpp): Fix `DemotePHIToStack` iterator invalidation UAF in `specialize_paths`.
- [pe_patcher.cpp](../src/pe_patcher.cpp): Fix `chkstk_stub_off` missing `karyo_buf.resize` (jumping into `0xCC`) and emit proper x86/x64 `__chkstk` probe stubs.
- [overlay.cpp](../src/overlay.cpp): Fix integer wraparound in `OverlayMap::deserialize` bounds checks and enum validation.
- [workspace.cpp](../src/workspace.cpp): Validate 64-char hex blob hashes in `Workspace::get_blob` to prevent path traversal.
- Add targeted C++ and Python regression tests for every Phase A fix.

---

## Phase B — P1 Lifter, Passes & IR Verbs Soundness + Proposal 5.1
**Goal:** Make static SLEIGH $\rightarrow$ LLVM lifting, pre-LLVM normalization, and IR mutation verbs sound.

- [llvm_lifter.cpp](../src/llvm_lifter.cpp):
  - Remap intra-instruction relative `CPUI_BRANCH`/`CPUI_CBRANCH` offsets in `eliminate_dead_flags_in_block`, respect intra-instruction CFG (`SHL r, cl`, `REP*`), and track `Unique` liveness by byte range.
  - Fix `CPUI_CBRANCH`/`CPUI_BRANCH` for last-instruction `CMOVcc`/`REP*` and mid-block `REP*`.
  - Guard oversized shifts (`INT_LEFT`/`RIGHT`/`SRIGHT`) against LLVM `poison`.
  - Use `Align(1)` on all `addrspace(1)` loads/stores; mangle bitwidths into polymorphic `CPUI_CALLOTHER`/`default:` intrinsic names.
  - Fix `promote_stack` (dominating-store check over full byte range, 32-bit `SExt`, overflow guards).
  - Fix `specialize_paths` (cloned PHI cleanup, `scan_stores` invalidation & width checks) and `cleanup_split_phis` (`hasOneUse()` check).
- [ir_verbs.cpp](../src/ir_verbs.cpp): Fix `erase_if_dead` (`mayHaveSideEffects()`), `fold_table_load` (bounds, non-inbounds GEP, 32-bit `SExt`, GEP scale), and PHI-safe `replace_indirect_br`/`redirect_branch`.
- **Proposal 5.1:** Range-checked `promote_memory_arena` (proving `[0, size)` via `computeKnownBits`/`ConstantRange`, `Or`-as-`Add` disjointness check, mixed `select` load/store splitting).

---

## Phase C — P1 `ConcolicExplorer` Soundness + Proposals 1, 2 & 4
**Goal:** Eliminate silent miscompilations in concolic devirtualization and land site-scoped resumption, boolean cone evaluation, and `RET` telemetry.

- [concolic_explorer.cpp](../src/concolic_explorer.cpp):
  - Run `promote_all_arenas()` before Round-1 SROA destroys arena allocas.
  - Clobber volatile regs (`RCX..R11`, `CF..OF`, `XMM0..5`) and `arena_allocas_` in LLVM IR on external/indirect calls; unify `emit_external_call` & `emit_indirect_call`; clear `reg_twoval`/`mem_twoval` consistently.
  - Fix `max_node_revisits` cap (emit unexplored leaf or full widen instead of branching into stale concrete block), `enqueue_target` fixpoint check (`twoval`/`branch_tag`) & `incoming_edges_` rollback on `key_widened`.
  - Fix `SymMemOverlay::merge_from` under `writable_image_unknown`/`writable_image_invalidated`.
  - Hash `r.data` bytes in `compute_overlay_fingerprint` and clear `block_cache_` on `resume(new_overlay)`.
  - Fix `precarve_ext_stack_subbuffers`, `attach_induction_loops_to_subbuffers`, `remap_ext_stack_helpers_and_frame`, `TargetKind::IndirectCall` / symbolic `CPUI_RETURN`, `mem_store` caller-stack mapping, `CPUI_FLOAT_*` 80-bit x87 fallback, and `build_initial_state` overrides.
- **Proposal 1:** Explicit `site_id` operand on `@karyo.jump_indirect`, `JumpIndirectSiteInfo`, and per-site `site_targets` injection.
- **Proposal 2:** Native C++ `eval_boolean_domain_cone` (scalar + `<2 x i64>`/`<2 x i32>`) replacing `collect_finite_targets_from_val`.
- **Proposal 4:** `ConcolicRetSite` stack-balance & `CPUI_RETURN` telemetry on `ConcolicReport`.

---

## Phase D — P2 Z3, CoBRA & Emulator Verification Soundness + Proposal 5.2
**Goal:** Ensure `verify_equiv`, `CoBRA`, and `verify_by_emulation` never produce false positives (`Proven` / `passed=True`), and bound SMT pass latency.

- [z3_engine.cpp](../src/z3_engine.cpp):
  - Model final `addrspace(1)` RAM writes, impure external calls, return reachability conditions, and loop-unrolling truncation in `verify_equiv`.
  - Fail closed (`EquivStatus::Unknown`) on unhandled instructions / `ConstantExpr`s; implement `umul`/`smul_with_overflow` flags; fix `fold_opaque_predicates` FP casts & `cone_memo` clearing; fix `eval_concrete_function` `i1` loads/stores & `AllocaInst` array sizes; fix `resolve_in_module_indirect_branches` PHIs & loop-iteration target merging; add `z3::eq` dedup in `merge_incoming`.
- [cobra_mba.cpp](../src/cobra_mba.cpp) & [CobraPass.cpp](../third_party/cobra/lib/llvm/CobraPass.cpp): Fail closed on Z3 timeout when `verify_z3=true`; fix `Z3Verifier.cpp` `kShr` shift wrapping and `max_vars` shift UB.
- [emulator.cpp](../src/emulator.cpp): Fix `max_insns` `halted_cleanly` false positive; harden `verify_by_emulation` (unmapped `compare_mem`, callee-saved GPRs, non-colliding scratch base) and `win32_stdcall_pop_bytes`.
- **Proposal 5.2:** `PassBudget` (`timeout_ms`, `max_z3_queries`, `PassRunReport`) across Z3 and CoBRA passes.

---

## Phase E — P3 PE Patcher, Disasm, Workspace/Python Hardening + Proposal 3
**Goal:** Harden binary patching, CFG recovery, persistence, and Python/CLI ergonomics, and add graph-level IR inspection/mutation verbs.

- [pe_patcher.cpp](../src/pe_patcher.cpp): Fix `build_raw_state_shim` pre-decrement `RSP`/`ESP`; give `.data`/`.bss` writable permissions; add `DIR64` reloc for 14B x64 detours; strip stale `.reloc` entries in overwritten ranges; fix x86-32 `call_indirect` stub; add COFF bounds/null checks, `IMAGE_SYM_ABSOLUTE`/COMMON symbols, and ordinal imports; align `placed_in_wipe` to `max_coff_align`.
- [pe_image.cpp](../src/pe_image.cpp) & [disasm.cpp](../src/disasm.cpp): Prioritize `EXCEPTION_TABLE` over `.pdata` section name; BFS-order `build_cfg` truncation and prune dangling successors; preserve `extra_edges` on `ret`; exclude `GS:`/`FS:` from flat `mem_target`.
- [workspace.cpp](../src/workspace.cpp), [python_module.cpp](../src/python_module.cpp), [python/karyo/](../python/karyo/): Atomic CAS blob writes; checked SQLite wrapper + `sqlite3_busy_timeout` + transactional RMW; UTF-8/NULL/exception guards in C-API; fix `z3.py` `_native_loader`, `Project.patch_binary` unsynced `LiftedIR`, `ConcolicConfig` copy & strict kwargs, `cli.py` `cobra-simplify`.
- **Proposal 3:** Read-only SSA/CFG graph queries (`preds`, `succs`, `def_of`, `users_of`, `sccs`, `dominates`) and PHI-safe verbs (`fold_icmp`, `fold_branch`, `prune_switch_default`, `prune_covered_switches`).

---

## Phase F — Performance & Core Data Structures (`improvements.md` §2)
- Interval-indexed `OverlayMap` + coalesced IAT regions.
- Zero-copy `std::shared_ptr<const CachedBlock>` in `ConcolicExplorer::explore_batch`.
- Worklist-based `cleanup_partial_regs` / `simplify_mba` / `cleanup_split_phis`, reused `PassBuilder` in `specialize_paths`, and incremental monotone joins in `enqueue_target`.

---

## Phase G — Architecture & Modularization (`improvements.md` §1 & §5)
- Shared `x86_reg_layout` + `pcode_lowering` core between `LLVMLifter` and `ConcolicExplorer`.
- Split `concolic_explorer.cpp`, `llvm_lifter.cpp`, and `python/karyo/project.py` into focused modules.
- Migrate `python_module.cpp` to `nanobind` + auto-generated `.pyi` stubs.
- Register Karyo passes as native LLVM `PassInfoMixin` passes.
- Unify `cli_main.cpp` and `python/karyo/cli.py` schemas + relocatable `scikit-build-core` wheel with bundled SLEIGH specs.

---

## Phase H — Capabilities & Lifter Verification (`improvements.md` §3 & §4)
- Differential lifter oracle (Unicorn vs. lifted+compiled COFF).
- Full `YMM`/`ZMM` & x87 FPU lifting, Win32 API signature database, lightweight interprocedural Mod/Ref & stack summaries, and symbolic COFF relocations in `PEPatcher`.
