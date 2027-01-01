# Karyo — Architecture & Design Specification

**Version:** 0.2.2  
**Scope:** Standalone, headless, agent-first reverse engineering and deobfuscation framework for **Windows PE (PE32 / PE32+) x86 / x86-64** binaries.

---

## 1. Vision & Goals

Karyo bridges static disassemblers and compiler/SMT toolchains for automated Windows x86/x86-64 deobfuscation.

### Core Design Principles
1. **Windows x86 / x86-64 Only:** Every layer (PE parsing, disassembly, semantics, lifting, ABI modeling, COFF codegen) targets PE32 / PE32+ exclusively.
2. **Interleaved Recovery & Simplification:** CFG discovery, LLVM passes, Bitwuzla SMT, and Unicorn emulation feed each other iteratively.
3. **Deobfuscation-First IR:** Minimal intrinsics, pre-LLVM dead-flag elimination, `addrspace(0)` vs. `addrspace(1)` separation, and constant overlays unlock standard LLVM passes (`SROA`, `InstCombine`, `GVN`, `SCCP`, `DCE`).
4. **Verifiable Experiments:** Transforms run inside transactional commits/branches with automatic metrics diffs, rollback, and Bitwuzla or relocated-PE equivalence checks.
5. **Recompilable Output:** Cleaned functions emit native COFF (`.obj`) files linked/patched back into the target PE.
6. **Agent-First (No MCP, No CLI):** Persistent local workspace (`state.sqlite` + `objects/`), OOP Python API over C++20, and `skills/karyo/SKILL.md`.

### Target Obfuscation Classes
- **Compiler-level:** MBA, CFF, opaque predicates, bogus control flow, instruction substitution, constant/string encryption (OLLVM, Tigress, Plutonium, Polaris).
- **Virtualization:** Stack/register VMs, bytecode dispatchers, handler chaining, context shuffling (custom VMs, VMProtect/Themida-style).

---

## 2. Technology Stack & Guardrails

| Layer | Component | Role |
| :--- | :--- | :--- |
| **Core** | C++20, CMake (Ninja) | LLVM PassManager/IRBuilder, Bitwuzla C++ API, LIEF, Zydis. |
| **PE / Patcher** | **LIEF** | PE32/PE32+ sections, IAT/exports, `.pdata`, relocations, section injection. |
| **Disasm / Enc** | **Zydis** | Zero-allocation x86/x64 decoding/encoding for CFG scans and trampolines. |
| **Semantics** | **Ghidra SLEIGH** | `x86.sla`/`x86-64.sla` behind `SleighEngine` (~50 P-Code ops). |
| **Opt / Codegen** | **LLVM 19.x** | NewPM optimization + COFF `.obj` (`x86_64`/`i386-pc-windows-msvc`). |
| **SMT** | **Bitwuzla 0.9.1** | Read-only IR → BV/Array queries and equivalence proofs. |
| **Emulator** | **Unicorn Engine** | Concrete x86/x64 unpacking, snapshots, traces, and diff-testing. |
| **Storage** | **SQLite3 + zstd CAS** | Experiment DAG, metadata, deduplicated `.bc`/overlay/COFF blobs. |
| **Python API** | **`nanobind`** | In-process `_karyo_native` extension + `.pyi` stubs, GIL-released. |
| **Verification** | **GTest, pytest, `karyo-fuzzer`** | Unit/E2E tests, Unicorn/Bitwuzla differential fuzzer, optional ASan+UBSan (`KARYO_ENABLE_SANITIZERS=ON`). |

### Mechanical Guardrails (`.githooks/karyo-guard`)
- **Acyclic CMake DAG:** Validates transitive link allowlists and cycle freedom in `CMakeLists.txt`.
- **Layering & Read-Only:** Forbids `src/passes/` includes from lower layers, upward includes in `karyo_ir_analysis`, and non-`const` `llvm::Module&` in `SmtEngine`.
- **Single-Owner Evaluators:** Restricts IR op evaluator switches (`SDiv`/`UDiv`/`SRem`/`URem`/`Shl`/`LShr`/`AShr`) to `ir_semantics.{hpp,cpp}` and `smt_ir_eval.cpp`.
- **Metadata & Hygiene:** Bans `bb_`/`sub_` name scraping (use `!karyo.va`), silent `UndefValue::get` in CFG/PHI rewriters, bare `instcombine`, unbounded `instcombine<no-verify-fixpoint>`, and fatal `instcombine<max-iterations=N>` without `no-verify-fixpoint`; requires `instcombine<max-iterations=8;no-verify-fixpoint>`, `intrinsics.hpp` constants, and `DataLayout::getIndexSizeInBits`.
- **Ratchets & Commits:** Enforces per-file `KARYO-ALLOW:` ceilings (`KARYO_ALLOW_BASELINE`) and LOC ceilings (`FILE_LOC_BASELINE`, default 2000 `.cpp` / 600 `.hpp`). Commit guard requires `[CONFIRMING: DOCS UPDATED OR NO CHANGES NEEDED]` and `Root cause:` on `fix:` commits.

---

## 3. High-Level Architecture

```text
  Agent / User (Python OOP API + SKILL.md)
                     |  nanobind (_karyo_native)
       Project Facade & Experiment Engine (state.sqlite + zstd objects/)
                     |
  +----------+----------+----------+----------+----------+----------+
  | Base/PE  | Discovery| Concolic | Lifter & | Read-Only| COFF &   |
  | Overlay  | & Unicorn| Engine   | Deobf    | Bitwuzla | PE Patch |
  | LIEF     | Zydis    | Pure-PC  | Passes   | SMT      | Relocs   |
  | Win32 DB | Emu/Trace| Sessions | CoBRA    | CoI/Equiv| Detours  |
  +----------+----------+----------+----------+----------+----------+
```

### Strict Acyclic CMake DAG (`karyo_core`)
```text
karyo_base
 ├── karyo_emulator    (emulator.cpp, src/emulator/{uc_setup,win32_env,seh_dispatch,ttd_record,ttd_query}.cpp + Unicorn/zstd)
 ├── karyo_patcher     (pe_patcher.cpp, pe_runtime_stubs.cpp)
 ├── karyo_workspace   (workspace.cpp + SQLite3/zstd)
 └── karyo_ir_analysis (read-only IR analysis)
      └── karyo_smt    (read-only Bitwuzla SMT)
           └── karyo_passes (lifter, COFF, 29 passes, CoBRA, ir_verbs)
                ├── karyo_concolic (+ karyo_emulator)
                └── karyo_trace_lifter (+ karyo_emulator)
                     └── karyo_project (+ patcher, workspace, emulator)
```

### Module & File Layout
- **`karyo_base`:** `overlay`, `pe_image`, `abi_spec`, `coff_symbols`, `win32_abi_db` (+ `win32_abi_db_table.inc`), `disasm`, `func_summary`, `sleigh_engine`, `pcode_normalize`, `x86_semantics`, `pcode_lowering`, `pcode_userop_lowering`, `intrinsics`.
- **`karyo_emulator`:** `src/emulator.cpp`, `src/emulator/{uc_setup,win32_env,seh_dispatch,ttd_record,ttd_query}.cpp` + Unicorn + zstd.
- **`karyo_ir_analysis`:** `ir_semantics.{hpp,cpp}`, `alloca_analysis.{hpp,cpp}` (`classify_alloca_ptr_escapes`, canonical `!karyo.local_frame` codec), `finite_domain.hpp` + `finite_domain{,_structural}.cpp`, `iat_binding.{hpp,cpp}`, `lut_synth.{hpp,cpp}`, `ir_diagnostics.hpp` + `ir_diag_{sites,memory,loads}.cpp`.
- **`karyo_smt`:** `smt_ir_eval.{hpp,cpp}`, `src/smt/`: `smt_internal.hpp`, `cone_slice.cpp`, `concrete_eval.cpp`, `translator.cpp`, `verify_equiv.cpp`, `opaque_predicates.cpp`, `branch_comparisons.cpp`, `indirect_branches.cpp`.
- **`karyo_passes`:**
  - Lifter & top-level: `src/lifter/{lifted_module,llvm_lifter,coff_codegen}.cpp`, `llvm_passes.cpp`, `ir_verbs.cpp`, `cobra_mba.cpp`.
  - `src/passes/`: `overlay_fold.cpp`, `fold_const_overlay_loops.cpp`, `stack_arena_promote.cpp`, `promote_symbolic_stack_window.cpp`, `forward_alloca_loads.cpp`, `dead_alloca_stores.cpp`, `dead_alloca.cpp`, `fold_luts.cpp`, `fold_luts_analysis.cpp`, `fold_luts_fusion.cpp`, `localize_stack_frame.cpp`, `attach_provenance_allocas.cpp`, `compact_stack_frame.cpp`, `scalarize_allocas.cpp`.
  - `src/passes/` (cont.): `branch_cond_prop.cpp`, `branch_cond_prop_{cones,cfg}.cpp`, `mba_simplify.cpp`, `mba_linear_solver.cpp`, `mba_split_limbs_and_ivs.cpp`, `reg_phi_passes.cpp`, `path_specialize.cpp`, `finite_set_prop.cpp`, `cone_eval.cpp`, `flag_compare_fold.cpp`, `ir_cleanup_passes.cpp`, `cfg_rewrite.cpp`, `indirect_branch_pass.cpp`, `opaque_predicate_pass.cpp`, `branch_comparison_pass.cpp`, `region_slice.cpp`, `loop_invariants.cpp`.
- **`karyo_concolic` (`src/concolic/`):** `value_graph`, `eval_state`, `value_facts`, `value_facts_const`, `eval_walk_env`, `block_eval`, `block_eval_bounds`, `block_eval_mem`, `eval_walk`, `eval_walk_{join,calls}`, `abi_marshal`, `eval_lift`, `state`, `post_opt`, `site_mem_bundle`, `site_probe`, `site_probe_utils`, `walk_profile`, `explorer`.
- **`karyo_trace_lifter` (`src/trace/`):** `pcode_cache`, `stepper`, `observers`, `taint_lift`, `taint_simplify`, `concrete_oracle` — cached flat-POD SLEIGH P-Code concrete observer, lazy-taint straight-line LLVM trace slicer (`!karyo.trace_slice`), and COW 4KB-page perturbation oracle (`ConcreteForkOracle`).

---

## 4. Core Subsystems

### 4.1 PE Image, Virtual Memory & Overlay Maps
- **`PEImage`:** LIEF PE32/PE32+ loader exposing `VirtualMemory`, `R/W/X` sections, IAT, exports, `.pdata`, relocations, and image base.
- **`OverlayMap`:** $O(\log K)$ non-overlapping interval index (`spans_`) labeling `[va_start, va_end)` as `Constant`, `Mutable`, or `Volatile`:
  - **Base image:** `.text`/`.rdata` = `Constant`; `.data`/`.bss` = `Mutable`; IAT slots and Load Config `SecurityCookie` = `Volatile` (never folded statically; Unicorn reads initial bytes).
  - **Snapshot & agent overlays:** Captured Unicorn state marked `Constant`, or explicit `add_{const,mutable,volatile}` / `mark_{const,mutable,volatile}`.

### 4.2 Disassembly, Pattern Scanning & CFG Recovery
- **Zydis sweep:** Seeded from entry point, exports, `.pdata` (`(start_va, end_va, unwind_va)`), and direct calls; `decode_one` populates structured `OperandInfo`.
- **Formatting & scanning:** `format_disassembly`/`format_cfg_disassembly` (`show_disassembly`); `OverlayMap::find_bytes` & `find_pattern` (`?`/`??` wildcards).
- **Triage & CFG loop:** Metrics (cyclomatic complexity, indirect jumps, block variance, dispatcher score, bitwise density). Unresolved indirect transfers are recorded in `CFG::unresolved_indirect_blocks` (`BasicBlock::has_indirect_branch`) and resolved via LLVM, SMT, or Unicorn.

### 4.3 Lifting Pipeline: x86 → SLEIGH P-Code → Clean LLVM IR
Single semantic source of truth: **SLEIGH P-Code → Pre-LLVM Normalization → LLVM IR → Bitwuzla SMT**.

1. **SLEIGH & Shared Lowering:**
   - `pcode_normalize.{hpp,cpp}` handles branchless `bsf`/`bsr`/`tzcnt`, `shr 1` `OF` fixup, `pushf*` bit 1, `DIV`/`IDIV` `#DE` traps, and 8-byte branch widening.
   - `x86_semantics.hpp` owns sub-register/mask/div-definedness rules; `pcode_lowering.hpp` lowers libcall-free float ops, fences, `@llvm.trap()`, `intrinsics::get_or_insert_x86_*`, and 3-arg `@karyo.jump_indirect` (legacy `Kind::Swi` removed).
   - Supports GPRs, x87 `x86_fp80`, SSE/AVX2/AVX-512, and `LOCK` `atomicrmw`/`cmpxchg`.
2. **Pre-LLVM Normalization:** Byte-range backward dead-flag elimination over `CF/PF/AF/ZF/SF/OF` (~70–80% noise drop), sub-register coalescing, and native LLVM intrinsics (`bswap`, `ctpop`, `ctlz`, `cttz`); opaque system ops emit `@karyo.intrinsic.*` / `@karyo.x86.*`.
3. **LLVM IR Emission (`src/lifter/`):** `lifted_module.cpp` stamps missing Windows triples/DataLayouts; `llvm_lifter.cpp` emits fail-closed `@karyo.intrinsic.unexplored`, `@llvm.trap()` defaults, and `TargetWriteSummary`-checked `resolve_iat_load_target`; `coff_codegen.cpp` emits COFF.
   - **Address spaces:** `addrspace(0)` = local register allocas / promoted stack & VM context; `addrspace(1)` = target PE virtual memory.
   - **Dual ABIs & `FuncAbiSpec` (`abi_spec.{hpp,cpp}`):** Declarative `FuncAbiSpec` (`CallingConv`: `Auto`/`Cdecl`/`StdCall`/`ThisCall`/`FastCall`/`VectorCall`; `AbiValKind`: `Gpr`/`Gpr64`/`F32`/`F64`/`Vec128`/`Void`) for both static (`LiftOptions::abi`) and concolic (`ConcolicOptions::abi`) lifters: Win64 `ccc` (`RCX/RDX/R8/R9`, `XMM0..3` `f32`/`f64`, stack `[RSP+0x28+]`, `RAX`/`XMM0` incl. `<2 x i64>` return), Win64 `vectorcall` (positional slots `0..5` in `XMM0..5` incl. `<2 x i64>`), x86-32 `vectorcall` (`inreg` `ECX`/`EDX` + independent `XMM0..5`, stack `f32`/`f64` callee-cleaned), and x86-32 `cdecl`/`stdcall`/`thiscall`/`fastcall` (`Vec128` in `XMM0..2`, 16B-aligned stack `Vec128`); fails closed on Win64 `ccc` `Vec128` params, `vectorcall` stack `Vec128`, non-`vectorcall` x86-32 `f32`/`f64`, and `raw_state_abi` + custom `FuncAbiSpec`. COFF `@@N` vectorcall demangling (`vectorcall_arg_bytes`, separate from `stack_bytes`) works across `PEPatcher`. Or `karyo.raw_state_abi` GPR struct (with opt-in `raw_state_stack_param` / `stack_param=True` lifting `(ptr noalias %state, ptr %karyo_stack)` so caller-stack loads/stores avoid uninitialized-alloca folding).

### 4.4 LLVM Deobfuscation Passes & Helpers
`include/karyo/llvm_passes.hpp` registers **29 NewPM module passes** (`<key=val;...>` params) plus LLVM 19 pass plugins (`load_pass_plugin` / `loaded_pass_plugins` → `PassPluginInfo`, registered before `register*Analyses`).
- `LiftedModule::run_passes` disables SLP/loop vectorization and interleaving unless explicitly named, and normalizes bare `instcombine` to `instcombine<max-iterations=8;no-verify-fixpoint>`.
- Removed legacy names: `cobra-simplify` (use `cobra_mba`), `promote_vm_context` (use `promote_memory_arena`).

#### Registered NewPM Module Passes (29)

| Pass (`name<params>`) | Contract & Soundness Boundary |
| :--- | :--- |
| `overlay_fold<trust_const=0\|1>` | Folds `addrspace(1)` constant, 2-const `select`, and 1-const/1-alloca `select` loads (or guarded 1-arm diamond loads) via `OverlayMap`. Fails closed on aliasing `TargetWriteSummary` writes/unmarked calls (exempts `karyo.preserves_const_overlay`); `trust_const=1` bypasses dynamic barriers only. |
| `fold_const_overlay_loops<max_iters=N;trust_const=0\|1>` | Evaluates and folds bounded pure single-block loops whose only memory reads are non-volatile `addrspace(1)` integer loads from `Constant`-marked `OverlayMap` regions (`strlen`, `wcslen`, `memcmp`, rolling checksums, and equal- or unequal-outcome 2-const `select` bases) up to `max_iters` (default `256`) via `ir_semantics`; fails closed on aliasing `TargetWriteSummary` writes, poison/UB, or out-of-range reads. |
| `fold_luts<max_combos=N;trust_const=0\|1>` | Synthesizes 0–4 input `Constant`-overlay LUTs (`fold_luts_analysis.cpp`, `lut_synth.cpp`; default `max_combos=65536`, `DominatorTree` + poison + write-guarded) and fuses bit-parallel/digit-lane/slice/equality ops (`fold_luts_fusion.cpp`). Run before `gvn`/`instcombine`/`default<O3>`. |
| `stack_promote` | Promotes constant-offset `rsp`/`esp`-relative slots (incl. aligned prologues and declared stack-passed `FuncAbiSpec` param slots) to `addrspace(0)` allocas. Lowers `karyo.raw_state_abi` caller slots via `state[sp_state_slot(arch)]` into `addrspace(1)`. |
| `partial_reg_cleanup` | Simplifies x86 bitmask idioms from partial register writes and canonicalizes guarded variable-count rotate/funnel-shift OR idioms (`rol`/`ror`/`shld`/`shrd`) into poison-free `llvm.fshl`/`llvm.fshr`. |
| `path_specialize<max_hops=N;max_iters=N>` | Specializes incoming arithmetic/`select` trees and pure merge blocks at high-fan-in state-PHI hubs (`DispatcherInfo`) into direct CFG branches, and peels small constant-entry natural `@karyo.jump_indirect` loops via LCSSA + `llvm::peelLoop`. |
| `mba_simplify` | CFG-preserving MBA/algebraic simplification: exact 2-level stratified Zhou/SiMBA linear-MBA solver (`mba_linear_solver.cpp`, arbitrary `i2..i128` `APInt` truth-table + Möbius projection, zero SMT, `undef`/`freeze_cone`-guarded), odd-affine IVs, PHI-pair cancellation, sign-bit range checks, 2-limb `ADD+ADC` & split-mul recombination, narrowed mul, `select`-linear merging, product parity. |
| `branch_cond_prop` | Lowers constant-`select` switches, inverts narrow-domain `icmp eq/ne` (`2..256`), simplifies `{0,1}` branches/`trunc i1`, lowers dead-arm `select`-ptr stores, specializes dominating subtrees/edge PHIs/loop exits, threads diamonds (`ir_semantics` + `freeze_cone` safe). |
| `finite_set_prop` | Forward lattice combining finite sets ($\le 8$ constants), unbounded `KnownBits`, and undef/poison tracking to fold constants and remove safe `FreezeInst`s. |
| `flag_compare_fold` | Folds `SF xor OF` into a single signed compare when proved via `cone_eval` (poison-as-either-value, `ssub.with.overflow` sign-bit tests). Schedule after `default<O3>`. |
| `cobra_mba<verify_smt;max_vars;min_ast_size;total_timeout_ms;max_exprs>` | Vendored CoBRA 36-pass MBA solver (linear/polynomial/mixed/narrowed `trunc`) with bounded DAG-to-AST budgets, fixpoint external-user peeling for nested MBAs, net-IR-op cost gating, `undef`-safe `freeze` reconstruction, overshift/dominance checks, and optional Bitwuzla/exhaustive verification. |
| `smt_opaque_pred<timeout_ms=N>` | Folds provably constant `i1` branch conditions from read-only `SmtEngine::find_opaque_predicates`. |
| `smt_branch_cmp<timeout_ms=N>` | Lowers 2-case `unreachable`-default switches and rewrites proven `i1` predicates (outside `collect_freeze_cone`) via `SmtEngine::find_branch_comparisons` to single `icmp` or modular range checks. |
| `smt_indirect_br<max_targets=N;timeout_ms=N>` | Rewrites complete `@karyo.jump_indirect` sites (`!karyo.va` lookup via `ir::block_entry_va`) into `SwitchInst`s using `cfg_rewrite` with pre-mutation dominance and PHI validation. |
| `cleanup_split_phis` | Collapses split arbitrary-width complementary-mask (`(m, full^m)`) PHIs/`select`s, closed PHI+`select` cycles (`i1..i128`/ptr), and correlated 2-pred loop backedge PHI groups into a shared `i1` PHI + header `select`s. |
| `forward_alloca_loads` | Escape-aware cross-block monotonic fixpoint byte-granular forwarding for static allocas (provenance-narrowed `as(1)` clobbers, poison-safe `select`s), plus intra-block same-base `as(1)` forwarding/CSE. |
| `dead_alloca_stores` | $O(N)$ post-order byte-granular DSE for static allocas, incl. escaped frames via `ptr_may_alias_escaped_alloca` and narrowed `as(1)` read intervals. |
| `dead_alloca` | Backward-reachability + `PostDominatorTree` elimination of non-escaping static allocas in dead dynamic-GEP RMW cycles. |
| `localize_stack_frame` | Rewrites synthetic `!karyo.local_frame` `IntToPtr`s, guarded stack `select`s, and provenance-proven `inttoptr`s (bounds-checked) onto local `addrspace(0)` allocas, folds unsigned comparisons between strictly in-bounds `(ptrtoint %static_alloca) + C` (`C < alloc_sz`) slots, and preserves `clobber_range` barriers. |
| `compact_stack_frame` | Splits frame (`!karyo.local_frame` / `%karyo_cstack*`) into minimal aligned escaped slice (`max(16, align)`) and private slice (`%karyo_cstack_priv`); drops dead self-stores/ret pushes, fails closed on unbounded escapes. |
| `scalarize_allocas<max_bytes=N;assume_isolated_slots=0\|1>` | Splits overlapping `i128`/`<2 x i64>`, lowers 2-arm `select ptr`, splits disjoint constant-offset clusters, and scalarizes small byte allocas. Default `0` demands zero exposure/aliasing; opt-in `1` splits non-blocked `ptrtoint`-escaped slots. |
| `prune_dead_clobber_ranges` | Erases `@karyo.intrinsic.clobber_range` barriers on non-escaping static allocas with no overlapping loads. |
| `prune_covered_switches` | Prunes unreachable defaults from switches provably covered by static finite-domain analysis. |
| `canonicalize_constant_calls` | Rewrites `call inttoptr (<VA> to ptr)` into named `@sub_<va>` calls recorded in `!karyo.extern_syms`. |
| `strip_dead_timing` | Opt-in erasure of unused `rdtsc`, `rdtscp`, and `cpuid` calls (keeps live calls intact against GVN CSE). |
| `strip_site_bundles` | Strips internal `"karyo.ret"`, `"karyo.rsp"`, `"karyo.regs"`, and `"karyo.mem"` call operand bundles (also run before COFF emission). |
| `stub_open_sites_for_preview<zero_clobber_regs=0\|1>` | Opt-in preview pass replacing live `jump_indirect`/`unexplored` with stub calls + `ret` (and optionally zeroing `clobber_reg.*`), tagging `!karyo.preview_stubbed` to block production COFF/patching/emulation. |
| `prove_loop_invariants<max_loop_blocks=N;max_iters=N>` | Greatest-fixpoint Hoare prover over natural loops: slices bodies via `extract_block_region`, clones non-aliased live-in static entry allocas with `clobber_range` havoc and pre-loop escape markers (remapping direct `ptrtoint`/constant GEPs), assumes dominating non-undef/poison header PHIs, checks `TargetWriteSummary`, shrinks monotonically until convergence, replaces proven PHIs. |
| `promote_symbolic_stack_window<max_window_bytes=N;min_accesses=N;assume_disjoint_bases=0\|1>` | Promotes constant-offset `addrspace(1)` windows rooted at an entry-dominating symbolic integer base into a local `addrspace(0)` alloca with non-speculative byte-level entry init and exact `may == must` exit writeback (excluding read-only slots and shrinking around disjoint non-hoistable init slots); fails closed on aliasing `as(1)` ops (opt-in `assume_disjoint_bases=1` treats distinct entry `Argument` constant-offset bases and—when the window `Argument` never escapes to memory/calls—linear `+1`-multiplicity dynamic offsets rooted at another single `Argument` with isolated `other_arg`/window-load, pure-intrinsic, and const-int residual cones as non-aliasing), memory-accessing/non-returning calls, or speculative accesses. |

#### Standalone Programmatic Helpers
- **`promote_memory_arena`** (`stack_arena_promote.cpp`): Promotes `[base_va, base_va + size)` arenas into `addrspace(0)` allocas; fails closed on aliasing `as(1)` ops/calls unless `assume_isolated=true`. Opt-in `localize_arena_ints=true` also rewrites in-range `ConstantInt` operands (skipping switch cases, `@karyo.*` intrinsics, operand bundles, and `ImmArg`s; stripping `nuw`/`nsw` and converting `or disjoint` to `add`) to `(ptrtoint %arena) + off` and attaches provenance accesses.
- **`extract_block_region` / `LiftedModule::extract_region`** (`region_slice.cpp`): Read-only single-entry slicer promoting live-ins to plain conservative params, preserving `!karyo.va`, `!karyo.extern_syms`, `!karyo.image_bounds`, and `!karyo.preview_stubbed`, returning a verified `LiftedModule`.

### 4.4b Composable VM Analysis & Concolic Devirtualization

#### Pure-P-Code Engine (`src/concolic/`)
- **`value_graph`:** Hash-consed pure-P-Code DAG (≤128-bit int/vec) with algebraic canonicalization via single-owner `eval_pure_pcode_op`.
- **`eval_state`:** Byte-granular CoW pages (64B regs, 256B mem) with SP/IAT provenance; separates `has_written_mem` (blocks folding on `Opaque`) from `has_defined_mem` (ignores bulk-clobbered `Opaque` in arg scans).
- **`value_facts`:** Vectorized finite-domain reasoner (≤4,096 combos) with `KnownBits` leaves, BFS frontier cutset fallback for >256-node DAGs in truth-table and Bitwuzla constant proofs (recording cutset leaves for domain-change invalidation), and correlation-preserving `apart`/`decided_by`/`with_known`.
- **`state`:** `ConcolicStateView`/`Proxy` (`pc()`, `from_va()`), shared `CachedBlock` cache, `x86_reg_layout.hpp`, and `StateExpr`/`NodeKey`.
- **`block_eval` + `block_eval_mem`:** Pure-P-Code block evaluator with `ValueGraph`+`UnknownOrigin` stack aliasing, atomics, x87/SSE/AVX, guarded `div`/`idiv`, and `SpecialInsnKind`s.
- **`eval_walk` + `eval_walk_{join,calls,env}`:** Min-depth topological worklist with `WayPhi` diamond joins, `Part` write splitting, loop `MergePhi` convergence + replay, `is_pending` frontier, `func_summary`, ABI/IAT boundaries, and live site injection/recovery.
- **`eval_lift`:** Direct-SSA lifter (no `%karyo_regs`), Win64 arg trim, lazy `%karyo_cstack`, guarded `kImageLoad` trampolines, `karyo.preserves_const_overlay`, and `"karyo.ret"`/`"karyo.rsp"`/`"karyo.regs"`/`"karyo.mem"` bundles.
- **`post_opt` & `site_probe`:** `ConcolicPostOptimizer` delegates compaction to `passes::compact_stack_frame_in_func` (`Full`/`Minimal`/`RegsOnly`/`None`), returning `PostOptResult` with `!karyo.local_frame` sync.
- **`explorer`:** Facade for `explore_concolic`, `resume`/`ConcolicSession`, and `explore_concolic_batch` with zero-copy raw-lift handoff, lazy re-lift, `dirty_blocks` mapping, and linear-chain coalescing.

#### `ConcolicOptions` / Python `ConcolicConfig` (7 Orthogonal Sub-Specs)
- **`fork_policy`:** `on` (`"setcc"`, `"two_val_load"`), `ranges`.
- **`memory`:** `writable_image` (`"file"|"unknown"`), `symbolic_store_invalidates_{writable,stack}`, `MemoryArenaSpec` list.
- **`node_key`:** Deduplication controls, incl. `hash_regs_in_ranges`.
- **`call_boundary`:** `CallBoundarySpec` (below).
- **`budgets`:** `max_nodes`, `max_nodes_per_va` (opt-in fail-fast per-VA cap), `max_node_splits`, `max_concrete_loop_iters` (no split-0 tie-back); caps emit `@karyo.intrinsic.unexplored` + `unreachable`. `walk_profile` (`walk_profile.cpp`) reports per-hot-VA `NodeKey` dimension cardinalities (`dominant_key_dim`, `out_of_image_vpc_nodes`, `sample_vpcs`) and loop-header `candidate_vips` (widened mapped VAs under constant `vpc`).
- **`indirect`:** `finite_domain`, `image_loads_in_walk` (default `true`), `max_rounds`, `max_refine_blocks` (default `16384` post-coalesce, `0` = uncapped), `recover_rsp_on_resume`, `recover_regs` (`false`), `refine_fold_luts` (`false`), `use_smt` (`smt_timeout_ms`, `smt_max_blocks`).
- **`post_opt`:** `level` (`"full"|"minimal"|"regs_only"|"none"`), `fold_luts_before_gvn`, `attach_dynamic_arena_accesses`, `keep_site_bundles`.
- **Top-level:** `abi` (`FuncAbiSpec`, locked across `resume()`), `initial_reg_policy` (`"symbolic"|"zero"`, non-args and scalar XMM upper lanes via chunked `@karyo.intrinsic.entry_reg`), `concrete_tsc` (fixes `rdtsc`/`rdtscp`), and `concrete_cpuid` (`CpuidMap`, exact `(leaf, subleaf)` precedence, fail-closed on symbolic `ECX`).

#### `MemoryArenaSpec` & Scratch Semantics
- Declares function-local `addrspace(0)` scratch copies initialized at entry with **no writeback** to `addrspace(1)` at calls/`ret`.
- `thread_private` defaults to `false` (preserves `LOCK`ed RMWs).
- `assume_isolated` defaults to `false`; `promote_all_arenas` fails closed on aliasing unpromoted `addrspace(1)` ops/calls unless opted in.
- Paired with `ValueGraph`+`UnknownOrigin` stack-alias filtering and escaped local-stack atomic RMW gating.

#### `CallBoundarySpec`, `CallEffect` & Win32 ABI DB
- **Scope:** `entry_end_va`, most-specific `internal_ranges`/`external_ranges`, `auto_inline_max_insns`, `defer_vas` (open `target_kind == "deferred"` sites).
- **Overrides:** `callee_effects` (`VA -> CallEffect | (name, arity[, pop])`, seeded via `Project::iat_callee_effects`) and `site_effects` (keyed by call-site `insn_va` or indirect-call `block_va`, covering indirect calls and promoted tail-jmps/`ret`s).
- **Arity inference:** `max_inferred_call_arity` (`0` → `32`), `has_defined_mem` scanning (summarized Win64 observes `Opaque` within `x64_max_stack_args`), Win64 indirect min `4`, trailing clobber/`EntryReg` trim for arity `<= 4`.
- **Policies & ABI:** `custom_call_effect_fn`/`custom_call_fn` (invoked with `target_va == 0` for symbolic indirect calls and promoted `!is_call` transfers under `speculative_indirect_tail_calls`), `volatile_clobber_policy` (`"opaque"` default; opt-in `"zero"` zeroes dead caller-saved volatile regs/flags on ABI-resolved calls only, overridable per `CallEffect`, always fail-closed opaque on unresolved/unknown calls), `clobber_constant_memory` (auto-on for protect/write-mem and unknown indirect calls), `auto_noop_security_cookie`, `speculative_indirect_tail_calls`, `CallingConv` (`cdecl`/`stdcall`/`thiscall`/`fastcall`/`vectorcall`), `is_variadic`, typed `param_kinds` & `ret_kind` (`gpr`/`gpr64`/`f32`/`f64`/`v128`/`void`), `noreturn_vas`, `int 29h` → `fastfail`, `force_succ`, `gs:`/`fs:` TEB/PEB, `cpuid`/`rdtsc`/ring-0 fallbacks.
- **`win32_abi_db` & Call Clobbering:** Generated `constexpr` table (`src/win32_abi_db_table.inc` from Win32Metadata, WDKMetadata, MinGW-w64) covering ~33k Win32/WDK/NTDLL/CRT exports plus x64 CRT FP/XMM typed signatures (`lookup_win32_api_typed_abi`), UCRT stdio helpers (`__stdio_common_vfprintf` etc.), and buffer length-argument mappings (`win32_api_arg_write_len_arg`). `clobber_call_memory` uses fixed widths, concrete length arguments (e.g. `ReadFile`), or full local/caller frame bounds when `stack_out_param_sync_bytes == 0`. Under `symbolic_non_arg_regs`, undeclared volatile `XMM0..5` seed as `EntryReg` (fail-closed instead of folding to `0.0`); kept internal callees whose `FunctionSummary::non_abi_input_regs` is non-empty emit `unknown_apis` diagnostics and `!karyo.custom_abi_call` metadata refused by `emit_coff_object`.

#### Resumable `ConcolicSession` & `ConcolicReport`
- Single-shot live resume (`ConcolicExplorer::resume` / `res.session.resume(...)`, tracking `session.consumed`) applies `site_targets`, `prune_dead_sites`, `resume_ir` (`!karyo.site`), and `"karyo.rsp"`/`"karyo.regs"`/`"karyo.mem"` recovery on the live graph without re-exploring prefixes.
- Pre-recovery `site.state_snapshot` cycle-ancestor check protects `compat` from tentative constants; `probe_resume_ir_state` opts out.
- `ConcolicReport`: `places`, `edges`, `unresolved_sites`, `dirty_blocks`, `vm_exits` reconciled 1:1 with `ret_sites` and `jump_indirect_sites` (`insn_va`, `block_va`, `xfer_kind`: `"jmp"|"call"|"ret"|"tail_call"`), `unknown_apis` (Python `UserWarning`), `resolved_indirect`, `first_vip_lost_va`, `first_rsp_lost_va`, `walk_profile`.
- Unknown `[RSP]` returns, open `@karyo.jump_indirect`, and closed `.swdef`/`.fswdef` defaults terminate with `@llvm.trap()` + `unreachable`.

#### `MicroEmulator` (Unicorn JIT)
- Haswell CPU model (`UC_CPU_X86_HASWELL`, enabling AES-NI, PCLMULQDQ, RDTSCP, RDRAND, BMI1/2), configurable `stack_size` (default 512 KB `kDefaultStackSize`; auto-placed below `kSyntheticImportBase` when larger), coalesced W^X mapping with ordered last-writer-wins `protect_ranges` (`"rwx"|"r-x"|"rw-"|"r--"|"---"`), fail-closed `snapshot_ranges` validation against mapped intervals, non-clobbering resume when `initial_regs` supplies `rsp`/`esp` (skipping synthetic `ret_sentinel` stack writes), ranged `pc_hooks` (`PcHookSpec` / `PcHookContext` with `read_reg`/`write_reg`/`read_mem`/`write_mem`/`set_pc`/`stop`/`return_from_call` and zero-GIL `return_const` stubs), 32-bit GDT `FS` TEB, `map_teb_peb` (including read-only Windows `KUSER_SHARED_DATA` at `0x7FFE0000`), and `noreturn` IAT halting via `lookup_win32_api` (`EmulationResult.hit_insn_limit` and `halted_at_noreturn` exposed in C++ and Python).
- **Opt-in Win32 Mini-OS & SEH/VEH (`EmulationOptions::win32_env` / `Win32EnvConfig`):** Enables a self-contained Windows user-mode runtime inside Unicorn: monotonic `VirtualAlloc`/heap allocator (`max_dynamic_alloc_bytes`), `PEB.Ldr` module lists with synthetic `kernel32`/`ntdll`/`ucrtbase` EATs, dynamic `GetProcAddress`/`LdrGetDllHandle`/`LdrGetProcedureAddress`/`LoadLibrary`/`GetModuleHandle`, TLS/FLS slots, `LastError`, `KUSER_SHARED_DATA.NtSystemRoot` + Haswell `ProcessorFeatures`, `Nt*`/`Zw*` memory/process/thread/system/object/anti-debug/context shims (`NtQueryVirtualMemory`, `NtRead/WriteVirtualMemory`, `NtQueryInformationProcess`/`Thread`/`SystemInformation`/`Object`, `NtSetInformationThread`, `NtGetContextThread`, `NtContinue`, `NtClose`, `RtlGetVersion`, `IsDebuggerPresent`, `CheckRemoteDebuggerPresent`, `BeingDebugged`/`NtGlobalFlag`), virtual `stdin`/`stdout`/`stderr` and case-insensitive `virtual_files`, lean CRT + `Rtl*Memory` shims, and exception dispatch (`VEH`, `UEF`, x86 `FS:[0]` `SEH`, x64 `.pdata` unhandled-fault diagnostics, `PAGE_GUARD` one-shot traps, hardware breakpoints `Dr0..Dr3`, and single-step `TF`, bounded by `max_exceptions`). Populates `EmulationResult::{api_calls,exceptions,dynamic_regions,stdout_bytes,stderr_bytes,exit_code}`.
- `break_on_pcs`, hit-counted `break_on_pc_hits` (`BreakpointHitSpec`), non-stopping `watch_pcs` (`BreakpointHit` GPR/`XMM` snapshots, also preserved on `TraceSnapshot::bp_hits`), `watch_write_ranges` (`mem_writes`), `watch_read_ranges` (`mem_reads`), `stop_after_indirect_jumps`, and `CpuidMap` parity with concolic and `TraceLifter`.
- `trace_truncated` signals the 250,000-entry `executed_pcs` cap; `fast_forward=True` skips global `UC_HOOK_BLOCK` and relies on Unicorn's native instruction-count limit for maximum JIT fast-forwarding into `TraceSnapshot`.

#### `TtdSession` (Native Unicorn Time-Travel Debugging)
- **Recording & Checkpointing (`src/emulator/ttd_record.cpp`):** Records deterministic Unicorn executions (optionally with `Win32EnvConfig`, `pc_hooks`, `cpuid`, and `protect_ranges`) using sparse zstd-compressed copy-on-write 4KB-page checkpoints (`checkpoint_interval`, `max_memory_mb`, `compress_checkpoints`) and per-interval dirty-page / executed-block indexes (plus optional `index_reads` read-page indexing).
- **Deterministic Non-Determinism Replay:** Intercepts `rdtsc`/`rdtscp` (`concrete_tsc_base`/`concrete_tsc_stride`) and `rdrand`/`rdseed` (`rdrand_seed`), and logs host-hook mutations, Win32 API side effects, and SEH/VEH exception transitions into a step-scheduled `ReplayEventLog` (`replay_events_in_range`) so every replay interval is bit-exact.
- **Navigation, Reverse Queries & Forking (`src/emulator/ttd_query.cpp`):** Provides $O(\text{checkpoint\_interval})$ `seek`, `step_forward`, `step_back`, `regs`/`regs_at`, `read_mem`, and range-clipped direct `find_bytes`/`find_pattern`; hoisted `UC_HOOK_BLOCK` + shared `TbDecodeCache`/`TbStepTracker` + ranged-hook interval-indexed reverse/forward queries (`last_write`/`next_write`/`write_history`, `last_read`/`next_read`/`read_history`, `prev_hit`/`next_hit`/`pc_hits`, `calls`, `exceptions`) with automatic per-interval `UC_HOOK_CODE` SMC fallback; and `fork_at` (`TtdForkOptions` with full Unicorn `uc_context` preservation, continuous TSC/`rdrand`, register/memory overrides, `stop_va`, `max_insns`, `pc_hooks`, `replace_pc_hooks`, `win32_env`) to branch an independent `TtdSession` from any step.
- **Symbolic Trace Bridge:** Materializes any step via `snapshot_at` (`TtdStateSnapshot`) directly into `TraceSnapshot::from_ttd` / Python `ttd.lift_slice(...)` to feed `TraceLifter` (`!karyo.trace_slice`) and Bitwuzla SMT without re-running from entry.

#### `TraceLifter` & `ConcreteForkOracle` (`src/trace/`)
- **Shared flat P-Code cache (`PCodeTraceCache`) & PC/call hooks (`PcHookSpec`):** Lazily lifts, normalizes (including collapsing SLEIGH's `cpuid_*` dispatch into canonical `cpuid`), and block-DCEs (`eliminate_dead_pcode_ops`) straight-line blocks into flat POD `FlatOp` arrays, sharing `eval_pure_pcode_op`/`eval_pure_pcode_op_apint`, `eval_pure_pcode_float_op` (32/64/80-bit x87 IEEE via `APFloat`), `eval_pure_pcode_userop` (`swap_bytes`/`bswap` plus SSE2/SSSE3/SSE4/AVX/AVX2 packed-integer ops including wrap & saturating add/sub, `pack*`, `pavg*`, `pmin*`/`pmax*`, `pcmpeq*`/`pcmpgt*`, `pmul*`/`pmadd*`/`psadbw`, `phadd*`/`phsub*`, `psign*`, `punpck*`, `pabs*`, `pshufb`, `movmsk*`/`pmovmskb`, `pmovsx*`/`pmovzx*`, `pshufhw`/`pshuflw`/`vpshufd`, `pblendw`/`vpblendw`/`vpblendd`/`blendps`/`blendpd`/`pblendvb`/`blendvps`/`blendvpd`), and `lower_pure_pcode_op`/`try_lower_pure_pcode_userop` as the single semantic source of truth. Handles `cpuid` (honoring `TraceSnapshot::cpuid` with Haswell defaults), deterministic `rdrand`/`rdseed` (`*IsValid` = 1), and shared `pc_hooks` across `observe`, `ConcreteForkOracle`, and `lift_trace` (firing before block lift so both mapped helpers and unmapped API VAs can be hooked, and failing closed in `lift_trace` if a hook reads tainted state without `allow_tainted_inputs=true`). Any unmodeled P-Code opcode, width, varnode space, or `CPUI_CALLOTHER` userop fails closed immediately with `stop_reason = "unsupported"` and diagnostics (never silently writes zeros or skips).
- **Concrete observer (`TraceLifter::observe`):** Pure concrete stepping (~3.5M x86 insns/s warm) with zero LLVM allocation, built-in `ShiftSample` (including source operand `src`) / `MulCluster` / `pc_hit_counts` / `MemAccessSummary` aggregation, optional `perturbations` for differential observation, and event-masked `TraceObserverSpec` callbacks.
- **Lazy-taint trace slicer (`TraceLifter::lift_trace`):** Emits straight-line LLVM IR only on tainted dataflow cones (byte-granular register/unique/memory taint composition, online `llvm::simplifyInstruction`, constant-rotation canonicalization/fusion (`@llvm.fshl`), bounded `KnownBits` bit-slice & ring-homomorphic low-bit `mul`-by-`odd<<k` Feistel peeling, and bounded XOR / wrapping add-sub linear cancellation that clears taint immediately when masks cancel to constants and prunes dead newly emitted IR, branchless `select` for tainted intra-instruction `CMOVcc`, immediate or delayed `at_step`/`at_pc` `Reg`/`Mem` injections, end-of-trace or mid-trace `RegAtPc`/`MemAtPc` captures, `BranchPolicy::{FreezeConcrete,AssertGuard,WarnAndFreeze,StopOnSymBranch}`, `MemoryTaintPolicy::{ConcreteAddrOnly,TrackByteRange}`, optional `max_tainted_ops` fail-fast cap returning `stop_reason="taint_budget"`), optionally optimized via `instcombine`/`early-cse` + post-`instcombine` chained rotation fusion + `simplifycfg,dce,adce`, and tagged with `!karyo.trace_slice`. Fails closed (`ok=false`, `stop_reason="unsupported"|"taint_budget"`, `module=nullptr`) on any unmodeled concrete/symbolic op or taint-budget overrun.
- **COW concrete oracle & slice verifier (`ConcreteForkOracle`, `eval_trace_slice`, `verify_trace_slice_against_oracle`):** 4KB copy-on-write paged working memory with transactional in-RAM `advance_to`/`snapshot` checkpointing and $O(|\text{dirty pages}|)$ rollback across `eval` / `eval_batch` differential probes (`xor_delta`, `RegAtPc`/`MemAtPc`, arch-masked `CaptureKind::Mem`), throwing `std::runtime_error` on `"unsupported"`, `"unmapped"`, `"halt"`, or `"max_steps"` when an explicit `stop_pcs`/`stop_on_write_addr` was missed without corrupting checkpoint state, plus concrete LLVM slice evaluation reusing `ir_semantics` to detect symbolic-branch drift.

#### IR Forensics & Project Discovery
- **`karyo_ir_analysis` (`ir_diagnostics.hpp`, `const llvm::Module&`):**
  - `diagnose_indirect_sites` (`ir_diag_sites.cpp`): `blocked_by_unknown_write`, `blocked_by_mutable_memory`, `dispatch_key_widened`, `finite_domain_overflow`, `blocked_by_call_return`, `symbolic_arg_dependent`.
  - `inspect_global_memory` (`ir_diag_memory.cpp`): VA-span clusters (`readonly_table`, `atomic_lock`, `arena_candidate`, `shared_global`).
  - `diagnose_residual_loads` (`ir_diag_loads.cpp`): `phi_ptr`, `aliased_by_unknown_write`, `non_const_overlay`, `cone_too_wide`, `arg_or_global_deref`, `synth_or_table_unfolded`.
- **Project:** `pdata_callees_in_range`, `external_ranges_from_pdata`, `call_graph` (bounded static graph with leaf-first `bottom_up_order`), and `summarize_function` (`FunctionSummary`: Mod/Ref, `stdcall_pop_bytes`, `observed_ret_pop`, `abi_input_regs`, `non_abi_input_regs`, `inferred_calling_conv`, `thunk_target`, `is_chkstk_probe`, and `to_call_effect`).

### 4.5 LLVM IR → Bitwuzla SMT Engine
- **Read-only (`src/smt/`):** `SmtEngine` accepts only `const llvm::Module&`; finds entries via `karyo.entry_func` and reuses `ir_semantics`, `finite_domain`, `iat_binding`.
- **Evaluator & CoI Slicer:** `smt_ir_eval.{hpp,cpp}` lowers scalar/integer ops (incl. `nsw`/`nuw`/`disjoint`/`exact`/`nneg` UB predicates, `FreezeInst`, overflow `ExtractValueInst`, scalar intrinsics). `ConeOfInfluenceBuilder` (`cone_slice.cpp`) slices backwards with dominating edge guards, speculative `guard_ub` rollback, isolated `FreezeInst` absorption, bounded ($\le 16$-block, $\le 8$-in) acyclic merge-PHI `ite`s, inductive PHI sets, and guarded `Constant`-overlay loads.
- **Translator (`translator.cpp`):** Little-endian `Array(BV64, BV8)` for `addrspace(1)`, per-translation `frame_mem` for non-escaping static allocas, incremental per-output queries, shared wall-clock `deadline` (`timed_out`/`complete`/`EquivStatus::Unknown`), `undef_tainted` cleared only by `FreezeInst`, constrained `ret_addr_ptr`, fail-closed on reachable `unreachable` / non-`nounwind` / unknown struct intrinsics.
- **Primitives:** `verify_equiv`, `find_opaque_predicates`, `find_branch_comparisons` (all CoI-sliced with guarded concrete pre-filtering), 3-tier `enumerate_indirect_sites` (`finite_domain` → CoI → bounded `SmtTranslator`), and relocated-PE `verify_by_emulation` (`EmulationInputCase`/`InputCase`, return regs incl. x86 `EDX`/`XMM0`, marshaled buffers/globals, callee-saved canaries, `RSP`/`ESP`, DF, synthetic PE for `from_raw_code`).

### 4.6 COFF Emission & PE Binary Patching
- **COFF Codegen (`coff_codegen.cpp`):** Relocatable `.obj` with `__chkstk`/`_chkstk`, symbolizing `addrspace(1)` constants across `inttoptr`/`GEP`/arith/`select`/atomics/`MemIntrinsic`s and proven ASLR-relocatable value operands recorded in `!karyo.reloc_vas` (x64 RIP-relative `LEA`, PE `.reloc`-covered immediates/pointers, and constant `add`/`sub` offsets) to `__karyo_va_<hex>` / `__karyo_iat_<name>` globals for true COFF relocations.
- **Preview & Trace-Slice Firewall:** `emit_coff_object(allow_preview=false)` (enforced by `patch_binary` and `verify_by_emulation`) refuses `!karyo.preview_stubbed`, `!karyo.trace_slice` (both propagated across `link`, `from_ir_like`, and `extract_region`, along with `!karyo.reloc_vas`), `!karyo.custom_abi_call`, and forbidden intrinsics (`jump_indirect`, `unexplored`, `clobber_reg.*`, `entry_reg`, `sys_insn`, `userop.*`). Opt-in `allow_preview=true` clones, runs `strip_site_bundles` + `stub_open_sites_for_preview(zero_clobber_regs=true)`, verifies, and emits preview COFF.
- **Shims & Stubs (`pe_runtime_stubs.cpp`):** Zydis ABI adapters (`.pdata`/`UNWIND_INFO` on x64, `ret N` on x86), `__chkstk`/`memcpy`/`memmove`/`memset`/`call_indirect`/`fastfail` stubs, and `karyo.raw_state_abi` alignment with `use_raw_state_shim`.
- **Mini-Linker & Detours (`pe_patcher.cpp`):** Injects `.karyo` section or fills `wipe_ranges` (dead VM/dispatcher bodies minus detour/patch/import slots), prioritizes `global_syms` over `__karyo_va_<hex>`, resolves `REL32`/`ADDR64`/`DIR32`, preserves `FF 15` `import_rewrites` via Zydis, emits `.reloc` only for in-image targets, and patches entry detours.

---

## 5. Experimental Session Model (Git-for-Deobfuscation)

```text
target.karyo/
├── state.sqlite   # Metadata, functions, CFGs, experiment DAG, metrics, audit log
└── objects/       # Content-addressed zstd blobs (LLVM .bc, overlays, .obj)
```
- **Operations:** `checkpoint`, `experiment()`, `commit`, `rollback`, `branch`, `checkout`, `diff`.
- **Metrics per commit:** `blocks`, `ir_insns`, `unresolved_indirect_jmps`, `mba_score`, `cyclomatic_complexity`, `equiv_status`.

---

## 6. Agent-First Interface (OOP Python API + `SKILL.md`)

No MCP, no CLI—agents use `import karyo` (`python/karyo/`):
- **`project.py` (`Project`):** `create(..., discover_functions=...)`, `imports` (`stub_va`), `iat_callee_effects`, `pdata_callees_in_range`, `external_ranges_from_pdata`, `call_graph`, `summarize_function`, `func_containing`, `emulate(..., input_case=..., protect_ranges=..., cpuid=..., fast_forward=..., break_on_pc_hits=..., stack_size=..., win32_env=...)`, `record_ttd`, `capture_trace_snapshot(..., win32_env=...)`, `trace_observe`, `lift_trace(..., max_tainted_ops=...)`, `concrete_oracle`.
- **`ttd.py`:** `TtdSession` (`seek`, `step_forward`, `step_back`, `regs`, `regs_at`, `read_mem`, `snapshot_at`, `find_bytes`/`find_pattern`, `last_write`/`next_write`/`write_history`, `last_read`/`next_read`/`read_history`, `prev_hit`/`next_hit`/`pc_hits`, `calls`, `exceptions`, `fork_at`, `lift_slice`), `Win32EnvConfig`, `TtdMemEvent`, `TtdPcEvent`, `Win32CallEvent`, `Win32ExceptionEvent`.
- **`trace.py`:** `TraceSnapshot` (`from_emulation`, `from_ttd`, `find_value`, `cpuid`, `bp_hits`), `InjectSpec` (`.reg`/`.mem`, `override_snapshot`/`at_step`/`at_pc`/`xor_delta`), `CaptureSpec` (`.reg`/`.mem`/`.reg_at_pc`/`.mem_at_pc`), `TraceStopSpec`, `TraceObservationReport`, `TraceLiftResult` (`eval_concrete`, `verify_against_oracle`), `ConcreteForkOracle` (`advance_to`, `snapshot`, `eval`, `eval_batch`), `BreakpointHitSpec`.
- **`function.py` (`Function`):** Lifting, isolated `replace_ir`, `compile_coff(out_path=None, *, allow_preview=False, embed_const_overlay=None)`, `emulate(..., win32_env=...)`, `record_ttd`, `verify_by_emulation` (`VectorDiffResult`).
- **`ir.py` (`LiftedIR`):**
  - Composition & queries: `clone()`, `link(..., internalize=, always_inline=)` (rollback-safe, metadata/taint-preserving), `image_bounds`, `external_call_targets`, metadata-only `inspect_blocks()`, forensic helpers, cached `ir.graph()` (`IRGraph`), `dominates`, `eval_boolean_cone`.
  - Transforms: `apply_pass`, atomic `with ir.edit() as tx:` (`IRTransaction`), single-op verbs (`prune_covered_switches`, `canonicalize_constant_calls`, `compact_stack_frame`, `strip_dead_timing`, `strip_site_bundles`, `set_param_range`, `stub_open_sites_for_preview`, `split_overlapping_allocas`, `promote_memory_arena`, `promote_symbolic_stack_window`), `extract_region`, `prove_loop_invariants`, `emit_coff` (with opt-in `allow_preview` and `embed_const_overlay`). Removed: `replace_call_with_iat`, `fold_icmps`, `promote_vm_context`.
- **`experiment.py` / `overlay.py` / `passes.py` / `smt.py`:** `Experiment` DAG, `OverlayMap`, `PassSpec.with_params(...)`, and read-only Bitwuzla bindings.
- **`types.py`:** `IRInstruction`, `IRValue` (>64-bit consts), `ConcolicSession`, `ConcolicResult` (`walk_profile`, `dirty_blocks`, `diagnose_sites`, `diagnose_walk`), `ConcolicConfig` (7 sub-specs), `UnknownApiDiagnostic`, `Win32ApiSig`/`lookup_win32_api`, `PassPluginInfo`/`load_pass_plugin`/`loaded_pass_plugins`, forensic dataclasses, `JumpIndirectSiteInfo`.
- **`skills/karyo/SKILL.md`:** Agent playbook synced with the public API via the commit guard.
