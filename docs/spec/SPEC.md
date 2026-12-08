# Karyo — Architecture & Design Specification

**Version:** 0.3  
**Scope:** Standalone, headless, agent-first reverse engineering and deobfuscation framework for **Windows PE (PE32 / PE32+) x86 / x86-64** binaries. *(Linux ELF support deferred to Phase 5+.)*

---

## 1. Vision & Goals

Karyo bridges the gap between static disassemblers (GUI-first, brittle under heavy obfuscation) and compiler/SMT toolchains (powerful, but fragmented and hostile to automated agents).

### Core Design Principles
1. **Windows x86 / x86-64 Only, Standalone Core:** No multi-architecture abstractions (unlike Remill/VEX). Optimize every layer—PE parsing, disassembly, semantics, lifting, Windows ABI handling, and COFF codegen—exclusively for Windows x86/x64 binaries.
2. **Interleaved Recovery & Simplification:** CFG discovery, LLVM optimization, Z3 constraint solving, and concrete micro-emulation feed into one another in a loop rather than a rigid one-way pipeline.
3. **Deobfuscation-First IR:** Minimal intrinsics, pre-LLVM dead-flag elimination, promotable registers/stacks (`addrspace(0)` vs. `addrspace(1)` target RAM), and constant memory overlays so standard LLVM passes (`SROA`, `InstCombine`, `GVN`, `SCCP`, `DCE`) actually simplify obfuscated code.
4. **Experiment-Driven, Verifiable Workflow:** Every transformation runs inside a transactional, snapshot-backed session with automatic metrics diffs, rollback/branching, and Z3-backed semantic equivalence verification.
5. **Recompilable End Output:** Cleaned functions compile back to native relocatable **COFF (`.obj`)** object files and can be linked/patched directly back into the target PE executable.
6. **Agent-First Interface (No MCP):** Persistent local workspace database (`SQLite` + content-addressed blob store) + OOP Python API (backed by the C++20 core) + thin CLI + an agent `SKILL.md` playbook.

### Target Obfuscation Classes
- **Compiler-level obfuscation:** Mixed Boolean-Arithmetic (MBA), control-flow flattening (CFF), opaque predicates, bogus control flow, instruction substitution, constant/string encryption (OLLVM, Tigress, Plutonium, Polaris).
- **Virtualization & Devirtualization:** Stack-based and register-based VMs, bytecode dispatchers, handler chaining, context shuffling (custom VMs, VMProtect/Themida-style patterns).

---

## 2. Technology Stack (C++20 Core, CMake)

| Layer | Component | Rationale |
| :--- | :--- | :--- |
| **Core Language & Build** | C++20, CMake (Ninja) | Direct access to LLVM C++ PassManager/IRBuilder, Z3 C++ API, LIEF, and Zydis. |
| **PE Loader & Patcher** | **LIEF** (`LIEF::LIEF`) | PE32/PE32+ parsing, sections, imports/exports, `.pdata` unwind entries, relocations, and section injection. |
| **Fast Disassembler / Encoder** | **Zydis** (`Zydis::Zydis`) | Native C99/C++ zero-allocation x86/x64 decoder & encoder for fast CFG scanning, instruction classification, and detour trampoline encoding. *(Selected over `iced-x86` due to lack of official C/C++ bindings for `iced`.)* |
| **Instruction Semantics** | **Ghidra SLEIGH (P-Code)** | Battle-tested x86/x64/SSE/AVX semantics (`x86.sla`, `x86-64.sla`) emitting ~50 P-Code ops—avoids hand-writing 1,500+ instruction lifters. Abstracted behind `IPCodeTranslator` so C++ `libsla` and embedded `pypcode` Sleigh specs plug in cleanly. |
| **Optimization & Codegen** | **LLVM (system available — 19.x)** | New PassManager (`opt` passes), custom deobfuscation passes, and `TargetMachine` COFF `.obj` emission (`x86_64-pc-windows-msvc` / `i386-pc-windows-msvc`). |
| **SMT Solver** | **Z3 (C++ API)** | Lifted from LLVM IR for opaque predicate solving, indirect jump resolution, MBA synthesis/verification, and equivalence proofs. |
| **Micro-Emulator** | **Unicorn Engine** | Lightweight concrete x86/x64 emulation for unpacking, trace-guided VM lifting, dynamic state capture, and differential testing. |
| **Workspace Storage** | **SQLite3 + zstd Content-Addressed Store** | Transactional metadata, CFG/symbols, experiment DAG (snapshots/branches/rollbacks), plus deduplicated `.bc`/overlay blobs. |
| **Python OOP API** | **C++20 `nanobind` Extension (`_karyo_native`)** | Direct in-process OOP Python API (`import karyo`) with auto-generated `.pyi` type stubs (`_karyo_native.pyi`) and unified C++/Python CLI JSON schemas. |
| **Testing, Fuzzing & Guards** | **GoogleTest + pytest + `karyo-fuzzer` + `karyo-guard`** | C++ unit tests, Python E2E tests, differential Unicorn/Z3 fuzzer, opt-in ASan+UBSan (`KARYO_ENABLE_SANITIZERS=ON`), acyclic `CMakeLists.txt` target DAG (`karyo_base` $\rightarrow$ `karyo_ir_analysis` $\rightarrow$ `karyo_z3` $\rightarrow$ `karyo_passes` $\rightarrow$ `karyo_concolic` $\rightarrow$ `karyo_project`, with `karyo_emulator`/`karyo_patcher`/`karyo_workspace` on `karyo_base`), and `.githooks/karyo-guard` (`diff` + `check-tree`) enforcing declarative layering, single-owner IR op evaluators, read-only `Z3Engine`, no `bb_`/`sub_` name scraping, `instcombine<max-iterations=4>` (banning `no-verify-fixpoint`), `intrinsics.hpp` constants, `DataLayout::getIndexSizeInBits`, `KARYO-ALLOW:` ratchets, and `Root cause:` annotations on `fix:` commits. |

---

## 3. High-Level Architecture

```text
                       ┌──────────────────────────────────────────┐
                       │    Agent / User (Python OOP API + CLI)   │
                       │         + Agent Skill (SKILL.md)         │
                       └────────────────────┬─────────────────────┘
                                            │ in-process C++ extension
                       ┌────────────────────▼─────────────────────┐
                       │         Session & Experiment Engine      │
                       │  SQLite DAG (commits, branches, diffs)   │
                       │  + Content-Addressed Store (.bc, blobs)  │
                       └────────────────────┬─────────────────────┘
                                            │
 ┌──────────────────────┬───────────────────┼───────────────────┬──────────────────────┐
 ▼                      ▼                   ▼                   ▼                      ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│ PE Image &   │ │ Discovery &  │ │  LLVM Lifter &   │ │  Z3 Lifter &     │ │  COFF Codegen &  │
│ OverlayMap   │ │ Emulation    │ │  Deobf Passes    │ │  Verifier        │ │  PE Patcher      │
│              │ │              │ │                  │ │                  │ │                  │
│ - LIEF PE32+ │ │ - Zydis fast │ │ - SLEIGH P-Code  │ │ - LLVM IR -> Z3  │ │ - LLVM TargetMach│
│ - VirtualMem │ │   disasm     │ │   -> Clean LLVM  │ │   BitVec / Array │ │ - COFF (.obj)    │
│ - OverlayMap │ │ - Interleaved│ │ - Dead-flag elim │ │ - Opaque pred    │ │   emission       │
│   layers     │ │   CFG builder│ │ - Pass helpers   │ │ - Equiv checker  │ │ - Mini-linker &  │
│ - .pdata fn  │ │ - Unicorn    │ │   (Overlay, VM   │ │ - Counterexample │ │   reloc resolver │
│   discovery  │ │   micro-emu  │ │    ctx, CFF, MBA)│ │   extraction     │ │ - Detour patcher │
└──────────────┘ └──────────────┘ └──────────────────┘ └──────────────────┘ └──────────────────┘
```

---

## 4. Core Subsystems

### 4.1 PE Image, Virtual Memory & Overlay Maps
- **Unified `PEImage` Abstraction:** Loads PE32 / PE32+ via LIEF into a virtual address space (`VirtualMemory`) with section permissions (`R/W/X`), imports (IAT), exports, `.pdata` runtime functions, relocations, and image base.
- **`OverlayMap` (First-Class Primitive):** Composable, layered view over virtual memory. Each layer maps `[va_start, va_end)` to bytes with mutability (`Constant`, `Mutable`, `Volatile`):
  - **Base Image Layer:** Original PE sections (`.text`, `.rdata` default to `Constant`; `.data`/`.bss` default to `Mutable`; IAT slots and the PE Load Configuration `SecurityCookie` default to `Volatile` so static/concolic passes never fold placeholder on-disk cookie/IAT values, while Unicorn still reads valid initial bytes). Backed by an $O(\log K)$ non-overlapping interval index (`spans_`).
  - **Snapshot Overlays:** Captured from Unicorn emulation (decrypted VM bytecode, unpacked code, resolved IATs) and marked `Constant` for LLVM folding.
  - **Agent-Defined Overlays:** Explicit memory assumptions (`overlay.add_const`, `overlay.add_mutable`, `overlay.add_volatile`, and range-level `overlay.mark_const`, `overlay.mark_mutable`, `overlay.mark_volatile`).

### 4.2 Disassembly, Function Identification, Pattern Scanning & Interleaved CFG Recovery
- **Fast Pass (Zydis):** Linear/recursive sweep seeded from PE entry point, exports, `.pdata` exception directory (`PEImage::pdata_entries()` exposing `(start_va, end_va, unwind_va)`), and direct call targets; `Disassembler::decode_one` populates structured Zydis `OperandInfo` (`reg`, `mem` with `segment`/`base_reg`/`index_reg`/`scale`/`disp`, and `imm`).
- **Disassembly Formatting:** `Disassembler::format_disassembly` and `format_cfg_disassembly` (`show_disassembly`) for inspecting function prologues, `VMENTER` thunks, dispatchers, and VM handlers.
- **Exact & Masked Wildcard Pattern Scanning:** `OverlayMap::find_bytes` and `OverlayMap::find_pattern` (supporting IDA/YARA-style `?` / `??` byte and nibble wildcards via layered `memcpy` + anchor scan) for locating VM signatures, CRT helpers (`memcpy`, `memset`, `__chkstk`), and dispatch tables across PE sections.
- **Function Identification & Obfuscation Triage:** Computes per-function obfuscation metrics (cyclomatic complexity, indirect-jump count, basic block size variance, dispatcher-loop score, instruction/bitwise-op density) for token-efficient agent triage.
- **Interleaved CFG Expansion:** Unresolved indirect branches (`jmp reg`, `jmp [mem]`, `call reg`) are explicitly recorded as `IncompleteEdge` nodes and iteratively resolved via LLVM constant folding, Z3 target enumeration, or Unicorn concrete traces.

### 4.3 Lifting Pipeline: x86 $\rightarrow$ SLEIGH P-Code $\rightarrow$ Clean LLVM IR

1. **Decode & Raw Semantics (SLEIGH P-Code $\rightarrow$ Shared `x86_semantics` & `pcode_lowering`):**
   - Translate basic block bytes using Ghidra's x86/x86-64 SLEIGH specs (`x86.sla` / `x86-64.sla`) into canonical `PCodeOp` sequences (varnodes: `Register`, `Unique`, `Const`, `Ram`), lowered through the shared `x86_semantics` (`include/karyo/x86_semantics.hpp`: sub-register write policy, shift/piece masking, division/remainder definedness predicates, byte-width conversion) and `pcode_lowering` (`include/karyo/pcode_lowering.hpp`) layers shared across `LLVMLifter`, `ConcolicExplorer`, and `Z3Engine`, supporting GPRs, 80-bit x87 FPU (`x86_fp80`, `ST0..ST7`), SSE (`XMM0..15`), and AVX2/AVX-512 (`YMM0..15`, `ZMM0..31`).
2. **Pre-LLVM P-Code Normalization:**
   - **Dead-Flag Elimination:** Backward liveness over `CF, PF, AF, ZF, SF, OF` before LLVM IR emission, cutting raw flag noise by ~70–80%.
   - **Sub-register Coalescing:** Normalizes partial register reads/writes (`AL`/`AX`/`EAX`/`RAX`) and x86-64 implicit 32-bit zero extension.
   - **Minimal Intrinsics:** Maps bit-manipulation/vector ops to native LLVM intrinsics (`llvm.bswap`, `llvm.ctpop`, `llvm.ctlz`, `llvm.cttz`); only opaque system ops (`syscall`, `cpuid`, `rdtsc`, `in/out`) emit `@karyo.intrinsic.*`.
3. **LLVM IR Emission:**
   - **Register Model:** Architectural registers emitted as entry-block `alloca`s (`addrspace(0)`), promoted to SSA immediately via `mem2reg`.
   - **Memory Model:** Target RAM accesses emitted via `addrspace(1)` pointers so LLVM's alias analysis cleanly separates local/promoted stack slots (`addrspace(0)`) from target heap/global RAM (`addrspace(1)`).
   - **Windows Function Signatures (Dual Mode):**
     - **Recovered Win64 / x86 ABI Mode:** Standard Win64 (`rcx, rdx, r8, r9`, `xmm0-3`, return `rax`/`xmm0`) or x86 `cdecl`/`stdcall`/`fastcall`.
     - **Raw/State-ABI Mode:** Explicit live-in/live-out register struct for obfuscated internal routines and VM handlers that violate standard ABIs.

### 4.4 LLVM Deobfuscation Pass Helpers & Composable VM Analysis

The 18 registered NewPM module passes (`include/karyo/llvm_passes.hpp`, plus the standalone programmatic helper `promote_memory_arena`) are implemented as standalone `karyo::passes::*` transforms operating directly on `llvm::Module&` (decoupled from `LiftedModule`) and registered as native LLVM New PassManager `PassInfoMixin` module passes, supporting arbitrary composition with nested LLVM pass pipelines and parameterized `<key=val;...>` NewPM syntax (e.g. `stack_promote,function(mem2reg,instcombine<max-iterations=4>),mba_simplify,cobra_mba<verify_z3=1;max_vars=4>,default<O2>`). Bare `instcombine` tokens in flat pipelines are normalized to `instcombine<max-iterations=4>`. Note: legacy `"cobra-simplify"` pass alias and `promote_vm_context` have been removed in favor of `cobra_mba` and `promote_memory_arena`.

| Pass / Helper | Purpose |
| :--- | :--- |
| **`OverlayConstantFoldPass`** | Folds `addrspace(1)` loads from constant addresses backed by the active `OverlayMap` into `ConstantInt`s (jump tables, encrypted strings, VM bytecode). |
| **`StackPromotionPass`** | Converts constant-offset `rsp`/`esp`-relative accesses (including `and esp/rsp, -align` aligned-frame prologues, raising `karyo_stack` alignment accordingly) into `addrspace(0)` `alloca`s so `SROA` + `mem2reg` eliminate push/pop noise. |
| **`ArenaPromotionPass`** | (`promote_memory_arena`) Promotes arbitrary `[base_va, base_va + size)` memory arenas (`%vmctx`, `%karyo_cstack`) into `addrspace(0)` allocas; fails closed on aliasing unpromoted `addrspace(1)` accesses/atomics/memintrinsics/impure calls unless `assume_isolated=true`. |
| **`CleanupSplit64PhisPass`** | (`cleanup_split_phis`) Collapses split 32/64-bit masked PHIs & Selects after `SROA`. |
| **`ForwardAllocaLoadsPass`** | (`forward_alloca_loads`) Sound flow-sensitive escape-aware (`alloca_analysis.hpp` `collect_alloca_escape_points`) intra-block byte-granular store-to-load forwarding for static allocas. |
| **`DeadAllocaPass`** | (`dead_alloca`) Sound backward-reachability + `PostDominatorTree` control-dependence dead-alloca elimination for non-escaping static allocas caught in closed dynamic-GEP RMW cycles (e.g., dead obfuscation chaff arrays). |
| **`LocalizeStackFramePass`** | (`localize_stack_frame`) Rewrites surviving typed `ConstantExpr::IntToPtr` synthetic concolic stack addresses recorded in `!karyo.local_frame` metadata and `derives_from_frame` `addrspace(1)` accesses onto the existing `%karyo_cstack_frame` / local `addrspace(0)` frame alloca (growing in-place if needed), preserving plain integer constants and all `@karyo.intrinsic.clobber_range` barriers; also applied automatically before COFF emission. |
| **`ScalarizeAllocasPass`** | (`scalarize_allocas<max_bytes=N>`) Runs `split_overlapping_allocas` (`i128`/`<2 x i64>` to `i64` pairs) followed by `scalarize_small_byte_allocas` (byte-granular `i8` alloca lowering for small non-escaping aggregate allocas). |
| **`PruneDeadClobberRangesPass`** | (`prune_dead_clobber_ranges`) Erases `@karyo.intrinsic.clobber_range` barriers on non-escaping static allocas when no load overlaps the barrier byte range. |
| **`PruneCoveredSwitchesPass`** | (`prune_covered_switches`) Prunes unreachable default edges from all provably covered switches in the module. |
| **`CanonicalizeConstantCallsPass`** | (`canonicalize_constant_calls`) Rewrites constant-folded `call inttoptr (<VA> to ptr)` calls into named `@sub_<va>` calls and records them in `!karyo.extern_syms`. |
| **`PartialRegCleanupPass`** | Simplifies x86 bitmask/shift idioms from partial register writes. |
| **`MBAAlgebraicPass`** | Fast CFG-preserving algebraic/linear/odd-affine & consecutive-product parity (`(x * ~x) & 1`, `(x * (x ± 1)) & 1`) MBA peephole simplification (`mba_simplify`). |
| **`BranchCondPropPass`** | Lowers `switch` on pure `select` trees of constants into `br i1` decision trees, sinks pure single-successor chains, specializes dominating branch/switch subtrees via exact `{0, 1}`-leaf boolean-cone implication (`analyze_boolean_cone_implications`) and integer edge equalities, folds correlated boolean ops, and threads correlated diamonds (`branch_cond_prop`), using `ir_semantics.hpp` (`karyo::ir` in `karyo_ir_analysis`) flag-checked evaluation (`nsw`/`nuw`/`exact`/`disjoint`/`nneg`) and `collect_freeze_cone` poison safety. |
| **`FiniteSetPropPass`** | Bounded finite-set ($\le 8$ constants) forward lattice propagation across PHIs, selects, casts, arithmetic, and comparisons (`finite_set_prop`) with flag-checked evaluation and `may_be_poison` / `collect_freeze_cone` safety. |
| **`CoBRAMBAPass`** | Vendored **Trail of Bits CoBRA** 36-pass MBA solver (`cobra_mba<verify_z3=0|1;max_vars=N;min_ast_size=N;total_timeout_ms=N;max_exprs=N>`) handling linear, semilinear/constant-masked, polynomial, mixed-product, and C-integer-promoted narrowed (`trunc`) MBAs with overshift guards, `DominatorTree` leaf-dominance checking, and Z3 `QF_BV` / exhaustive / full-width + PHI-arm equivalence verification. |
| **`OpaquePredicatePass`** | (`z3_opaque_pred<timeout_ms=N>`) Calls read-only `Z3Engine::find_opaque_predicates` and folds provably constant `i1` branch conditions into unconditional jumps in `src/passes/opaque_predicate_pass.cpp`. |
| **`PathSpecializePass`** | (`find_dispatchers` + `specialize_paths` / `path_specialize<max_hops=N;max_iters=N>`) Inspects high-fan-in state-PHI hubs (`DispatcherInfo`: `block_name`, `pred_count`, `succ_count`, `resolvable_preds`, `has_switch`, `state_phis`) and specializes incoming arithmetic/select trees + pure merge blocks into direct CFG branches. |
| **`IndirectBranchResolvePass`** | (`z3_indirect_br<max_targets=N;timeout_ms=N>`) Implemented in `src/passes/indirect_branch_pass.cpp` using read-only `Z3Engine::enumerate_indirect_sites` and `!karyo.va` metadata lookup (`ir::block_entry_va`, rejecting ambiguous duplicate VAs) to rewrite `@karyo.jump_indirect` calls with complete target sets across one or more functions into direct `SwitchInst` CFG edges via the shared `src/passes/cfg_rewrite.{hpp,cpp}` primitive (`rewrite_indirect_br_to_switch` / `redirect_terminator_edge`, shared with `src/ir_verbs.cpp`, with pre-mutation dominance + fail-closed PHI validation and exact multi-edge multiplicity). |
| **`PEPatcher` `wipe_ranges`** | Wipes dead-VM code and original dispatcher bodies during final PE patching. |

### 4.4b Composable VM Analysis & Concolic Devirtualization Primitives
- **`ConcolicExplorer` (`explore_concolic`, `ConcolicExplorer::resume` / first-class `ConcolicSession`, & `explore_concolic_batch`):** Modularized under `src/concolic/` (`state.{hpp,cpp}` abstract domain, lattice join, concrete `call_stack`, & stack-range alias analysis; `session.hpp` / `call_boundary.cpp` ABI/IAT classification, most-specific `internal_ranges`/`external_ranges` precedence, `auto_inline_max_insns`, & range-based `@karyo.intrinsic.clobber_range` stack sync; `step.cpp` structured `NodeStepper` SLEIGH P-Code executor; `indirect.cpp` targeted `resume()` RSP probing, indirect-call fallthrough continuity, & finite-domain/Z3 indirect-target resolver; `post_opt.{hpp,cpp}` standalone `ConcolicPostOptimizer` returning an explicit `PostOptResult` value without mutating caller state; and `explorer.cpp` worklist/batch facade preserving session callbacks across `resume()`). Features shared `std::shared_ptr<const CachedBlock>` caching across batch runs + CoW 256-byte page `SymMemOverlay` + unified register layout (`x86_reg_layout.hpp`: GPRs, 80-bit x87 `ST0..ST7`, 16-byte `XMM`, 32-byte `YMM`, 64-byte `ZMM`) + automatic lightweight interprocedural `func_summary` (`include/karyo/func_summary.hpp`: Mod/Ref, `noreturn`, bounded tail-jump following for x86 `stdcall_pop_bytes`) + online `llvm::simplifyBinOp` cancellation & intra-block SSA store-to-load forwarding (up to 128-bit integer/vector widths) + declarative `StateExpr` & hybrid C++/Python `NodeKey` (`(addr, VPC, RSP, call_ctx)` with rolling-key & concrete `hash_call_stack` disambiguation) + orthogonal `ConcolicOptions` & 1:1-mirrored Python `ConcolicConfig` sub-specs (`fork_policy`: `ForkPolicy` (`fork_on_setcc`, `fork_two_val_loads`, `setcc_ranges`), `memory`: `ConcolicMemorySpec`, `node_key`: `NodeKeySpec`, `call_boundary`: `CallBoundarySpec`, `budgets`: `ConcolicBudgetSpec`, `indirect`: `ConcolicIndirectSpec`, `post_opt`: `ConcolicPostOptSpec` — zero flat shims or fallbacks; `initial_reg_policy="symbolic"|"zero"`, `memory.writable_image="file"|"unknown"`, `post_opt.level="full"|"regs_only"|"none"`) + sound abstract state join (`TOP` widening on loops, configurable `budgets.max_node_splits` / `budgets.max_concrete_loop_iters` without unsound split-0 tie-back, `@karyo.intrinsic.unexplored` (`noreturn nounwind` + `unreachable`) leaf markers, symbolic non-arg entry GPRs via `@karyo.intrinsic.entry_reg`, explicit `memory.symbolic_store_invalidates_writable` / `memory.symbolic_store_invalidates_stack` policies with sound two-valued & bounded-range narrowing, explicit `indirect.finite_domain` / `indirect.max_rounds` / `indirect.recover_rsp_on_resume` / opt-in `indirect.use_z3` (`z3_timeout_ms`, `z3_max_blocks`) indirect-target controls, and explicit `post_opt.attach_dynamic_arena_accesses` control) + programmable `CallBoundarySpec` / `CallEffect` (`entry_end_va`, `internal_ranges`, `external_ranges`, `auto_inline_max_insns`, `callee_effects` (`VA -> CallEffect | (name, arity[, pop])`), `site_effects` for indirect call sites, `custom_call_effect_fn` in C++ with Python `custom_call_fn` mapping to it (`state.pc`), `auto_noop_security_cookie` (default `false`), `speculative_indirect_tail_calls` (default `false`); legacy `entry_va`, `custom_symbols`, and C++ `custom_call_fn` removed; x86 `calling_conv` (`cdecl`/`stdcall`/`thiscall`/`fastcall`, defaulting to `x86_fastcallcc` / `x86_stdcallcc` for x86 entry functions) & 64-bit `ret_bits` `EDX:EAX` returns, `noreturn_vas`, `int 29h` `@karyo.intrinsic.fastfail`, Win32 ABI signature DB `win32_abi_db.hpp` (including explicit `Win32ApiSig::stack_bytes` overrides for 64-bit by-value params such as `SetFilePointerEx`/`SetFileValidData`/`VerSetConditionMask`) for x86 stdcall pop bytes, instruction-VA-global `force_succ` open `SwitchInst` overrides for non-shared jump sites, conservative volatile GPR/SIMD/x87 + memory clobber specs, opt-in speculative `ret` tail-call recovery, post-optimization resolution of newly-constant indirect `call` sites into `!karyo.extern_syms` / IAT / `__karyo_va_*` symbols, `gs:`/`fs:` TEB/PEB lowering, and `cpuid`/`rdtsc`/ring-0 fallback lowering) + first-class resumable `ConcolicSession` (`ConcolicExplorer::resume` + `ConcolicResumeOptions` in C++; `res.session.resume(...)` / `res.resume(...)` with single-shot `session.consumed` tracking in Python; `resume_from` removed from `ConcolicConfig` / `explore_concolic`, accepting `resume_ir` or direct per-site `site_targets` / dead-branch `prune_dead_sites` for `!karyo.site` / `site_id` basic-block-scoped closed target expansion, unreachable-node pruning, and `!karyo.rsp_site` constant `RSP` recovery without re-exploring prefix nodes or cross-polluting shared VM handler VAs; `vm_exits` counts `CPUI_RETURN` transfers matching `sentinel_va` at `stack_top`) + structured `ConcolicReport` graph diagnostics (`places`, `edges`, `unresolved_sites`, `jump_indirect_sites` (`JumpIndirectSiteInfo`), `ret_sites` (`ConcolicRetSite`), `resolved_indirect`, `first_vip_lost_va`, `first_rsp_lost_va`).
- **JIT Fast-Path `MicroEmulator` Breakpoints & Watchpoints:** Coalesced interval memory mapping, minimal 32-bit GDT `FS` TEB descriptor setup on x86, clean `noreturn` IAT stub halting via `lookup_win32_api`, ranged `[pc, pc]` execution breakpoints (`break_on_pcs`) and non-stopping PC watchpoints (`watch_pcs`) with full GPR/`XMM` snapshots (`BreakpointHit`), ranged `watch_write_ranges` (`capture_write_regs`), `stop_after_indirect_jumps`, `map_teb_peb`, and explicit `EmulationResult::trace_truncated` signaling when `executed_pcs` hits the 250,000-entry cap for `<0.2s` dynamic VM layout auto-discovery when `record_trace=False`.

### 4.5 LLVM IR $\rightarrow$ Z3 Lifter & Verification Engine
- **Modularized Implementation (`src/z3/`):** `Z3Engine` is strictly read-only (`const llvm::Module&`) and split cleanly across focused TUs under `src/z3/` (`z3_internal.hpp`, `concrete_eval.cpp`, `translator.cpp`, `verify_equiv.cpp`, `opaque_predicates.cpp`, `indirect_branches.cpp`), identifying entry functions via the explicit `karyo.entry_func` attribute (`intrinsics::kAttrEntryFunc`) and sharing read-only `karyo::ir` IR semantics & analysis (`include/karyo/ir_semantics.hpp`, `src/ir_semantics.cpp` in `karyo_ir_analysis`).
- **Shared Expression Evaluator (`z3_ir_eval`):** `include/karyo/z3_ir_eval.hpp` / `src/z3_ir_eval.cpp` lowers pure scalar/integer LLVM values and instructions (`BinaryOperator` including `nsw`/`nuw`/`disjoint`/`exact` UB predicates, `CastInst` including `nneg` and `trunc nuw`/`nsw` UB predicates, `ICmpInst`, `SelectInst`, `FreezeInst`, overflow `ExtractValueInst`, and scalar bit/arithmetic `IntrinsicInst`s) into `z3::expr` bitvectors with fail-closed FP/vector/poison handling, shared by both `Z3Translator` and the Cone-of-Influence opaque predicate solver.
- **Translator & Sound Proof Primitives:** Maps LLVM scalar/pointer values via `z3_ir_eval` and `addrspace(1)` memory to little-endian Z3 `Array(BV64, BV8)` seeded with `OverlayMap` constants, using per-translation fresh local stack frames, shared `initial_caller_as0_` arrays with explicit caller-side effect probing, a constrained symbolic `ret_addr_ptr` (plus round-varying Stage 1 `ret_addr_va`) for `@llvm.addressofreturnaddress()`, unique positional parameter keys, fail-closed handling of reachable `unreachable`, non-`nounwind` declarations, and non-overflow struct-returning intrinsics, plus `freeze`-aware `undef` taint tracking (`undef_tainted` cleared only by `FreezeInst`, failing closed on second read of unfrozen `undef`).
- **Sound Cone-of-Influence Opaque Predicate Solver:** `find_opaque_predicates` slices backwards from each conditional branch using `llvm::DominatorTree` (`BasicBlockEdge`) dominating guards with rollback of `guard_ub` on speculative paths while treating loop `PHINode`s and unconstrained memory as free symbolic bitvectors—100% sound on arbitrary-iteration loops and $100\times$ faster than whole-function unrolling on 200–1,000+ block functions.
- **Primitives:** Read-only `verify_equiv`, `find_opaque_predicates`, `enumerate_indirect_targets` / `enumerate_indirect_sites` (combining the shared tri-state `finite_domain` (`include/karyo/finite_domain.hpp`) static IR boolean-cone/`SelectInst`/`PHINode`/overlay target evaluator with Z3 target enumeration; CFG rewriting lives cleanly in `passes::resolve_indirect_branches` and `passes::fold_opaque_predicates`), and **relocated-PE `verify_by_emulation`** (`EmulationInputCase` / `karyo.InputCase` with auto-marshaled buffer/string pointers checked for post-call byte equality, stack args, memory overrides, optional `compare_regs` + automatic x86 `EDX` (`i64`) and `XMM0` (`float`/`double`/vector) return verification, non-zero callee-saved canary seeding, `RSP`/`ESP` + callee-saved (`x86_reg_layout.hpp` `callee_saved_gprs`) + Direction Flag `abi_mismatch` checks, optional `overlay` for post-startup runtime state, and output/global buffer equality checks executed after `PEPatcher::patch_pe_to_memory` linking & relocation—supporting both PE-backed and `from_raw_code` projects via synthesized in-memory PE32/PE32+ images).

### 4.6 COFF Emission & PE Binary Patching
- **COFF Codegen (`llvm::TargetMachine`):** Emits relocatable Windows COFF `.obj` files (`x86_64-pc-windows-msvc` / `i386-pc-windows-msvc`) with `"no-stack-arg-probe"`, generalizing `addrspace(1)` pointer symbolization across direct `inttoptr(const)`, `GEP(inttoptr(va), idx...)`, indexed `inttoptr(add/sub/disjoint-or(va, idx))`, `select`, atomics (`atomicrmw`/`cmpxchg`), and `MemIntrinsic`s to DSO-local symbolic `__karyo_va_<hex>` globals (and `__karyo_iat_<name>` for IAT slots) so LLVM emits true COFF relocations (`IMAGE_REL_AMD64_REL32` / `IMAGE_REL_I386_DIR32`) without disassembly-based immediate guessing; refuses incomplete IR containing live `@karyo.intrinsic.unexplored` calls.
- **ABI Shim Generator & Built-In Runtime Stubs:** Wraps non-standard ABI functions with thin prologue/epilogue adapters encoded via Zydis (emitting Win64 `.pdata`/`UNWIND_INFO` unwind metadata on x64 shims and `ret N` via `stdcall_pop_bytes` on x86-32), honors `global_syms` (`extra_symbols` and patched targets) ahead of `__karyo_va_<hex>` parsing on both x86 and x64, synthesizes `.karyo` stubs for `__chkstk`, `memcpy`, `memmove`, `memset`, frame-preserving `karyo.call_indirect`, `karyo.intrinsic.fastfail` (`int 0x29`), and explicit intrinsic policies, and enforces `karyo.raw_state_abi` alignment with `use_raw_state_shim` in `Project::patch_binary` and `Project::verify_by_emulation`.
- **PE Mini-Linker & Detour Patcher (LIEF):** Injects a `.karyo` executable section or places code in-place within `wipe_ranges` (subtracting detour, raw-patch, and import-rewrite slots to prevent clobbering trampolines), resolves COFF relocations (`IMAGE_REL_AMD64_REL32`, `IMAGE_REL_AMD64_ADDR64`, `IMAGE_REL_I386_DIR32`, `IMAGE_REL_I386_REL32`), decodes `import_rewrites` sites via Zydis to preserve `FF 15` indirect calls, emits `.reloc` base relocation entries only for in-image targets (preferring `EXCEPTION_TABLE` on reload in `PEImage::load_bytes`), and patches detour jumps at each original function entry.

---

## 5. Experimental Session Model (Git-for-Deobfuscation)

Workspaces live in `target.karyo/`:
```text
target.karyo/
├── state.sqlite          # Image metadata, functions, CFGs, experiment DAG, metrics, audit log
└── objects/              # Content-addressed zstd-compressed blobs (LLVM .bc, overlays, .obj)
```
- **Operations:** `checkpoint`, `experiment()` context manager, `commit`, `rollback`, `branch`, `checkout`, `diff`.
- **Automatic Metrics:** Tracks `blocks`, `ir_insns`, `unresolved_indirect_jmps`, `mba_score`, `cyclomatic_complexity`, and `equiv_status` per commit.

---

## 6. Agent-First Interface (OOP Python API + CLI + `SKILL.md`)

- **No MCP.** Agents write concise Python scripts against `karyo.open("target.karyo")` or run `karyo <cmd>` / native `karyo-cli <cmd>` (both supporting `patch --raw-shim`, `--limit`, `--passes`, etc.).
- **Modular Python Package (`python/karyo/`):** Split by domain into `project.py` (`Project` with `create(..., discover_functions=...)`, `func_containing(va)`, `emulate(..., input_case=...)`), `function.py` (`Function` with per-vector `VectorDiffResult` in `verify_by_emulation`), `ir.py` (`LiftedIR` with authoritative `image_bounds`, C++-backed `external_call_targets` via `LiftedModule::external_call_targets()`, metadata-only `inspect_blocks()` without `bb_<hex>` name scraping, `apply_pass` preserving `arch`/`entry_va`/`image_bounds` via `module_from_ir_like`, cached `IRGraph` via `ir.graph()` for $O(1)$ `block`/`inst_at`/`preds`/`succs`/`instructions`/`def_of`/`users_of`/`sccs()`, `dominates`, boolean-cone solver `eval_boolean_cone`, atomic `with ir.edit() as tx:` `IRTransaction` supporting `replace_const`, `fold_icmp`, `replace_symbol_addr`, `fold_branch`, `redirect_branch`, `replace_indirect_br`, `prune_switch_default`, `erase_if_dead` with single-verify rollback, single-op verbs `fold_icmp`, `fold_branch`, `prune_switch_default`, `prune_covered_switches`, `canonicalize_constant_calls`, `replace_symbol_addr`, `split_overlapping_allocas`, `promote_memory_arena`; `replace_call_with_iat`, `fold_icmps`, and `promote_vm_context` removed), `experiment.py` (`Experiment`), `overlay.py`, `types.py` (`IRInstruction` with `predicate` and `flags` (`nuw`/`nsw`/`exact`/`disjoint`/`nneg`/`inbounds`/`volatile`/`atomic`), `IRValue.const_int` supporting >64-bit constants, `ConcolicSession`, `ConcolicConfig` with 7 nested sub-specs (`fork_policy`: `ForkPolicy`, `memory`: `ConcolicMemorySpec`, `node_key`: `NodeKeySpec`, `call_boundary`: `CallBoundarySpec`, `budgets`: `ConcolicBudgetSpec`, `indirect`: `ConcolicIndirectSpec`, `post_opt`: `ConcolicPostOptSpec`) and `initial_reg_policy`, `CallBoundarySpec` with `callee_effects` / `auto_noop_security_cookie` / `speculative_indirect_tail_calls`, `NodeKeySpec.hash_regs_in_ranges`, and `JumpIndirectSiteInfo` target diagnostics), `passes.py` (`PassSpec` with `.with_params(...)` / `PassSpec(...)` parameterized `<k=v;...>` formatting), `z3.py`, and `cli.py`.
- **`SKILL.md`** documents the OOP API, progressive-disclosure triage workflow, pass recipes, and Z3 equivalence verification patterns.

---

## 7. Phased Implementation Roadmap

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1** | CMake C++20 scaffold, LIEF PE32/PE32+ loader, `VirtualMemory` + `OverlayMap`, Zydis disassembler/CFG/triage, SLEIGH P-Code $\rightarrow$ dead-flag elim $\rightarrow$ clean LLVM IR lifter, `OverlayConstantFold` + `MBASimplify` pass helpers, COFF `.obj` emission, SQLite experiment DAG, Python OOP bindings + CLI + `SKILL.md`, full tests | **Complete** |
| **Phase 2** | Additional LLVM deobfuscation pass helpers (`StackPromotion`, `PartialRegCleanup`, `CFFUnflatten`), ABI shim generator, PE mini-linker & ASLR-safe detour patcher (LIEF), Unicorn differential execution E2E tests | **Complete** |
| **Phase 3** | LLVM IR $\rightarrow$ Z3 lifter, `verify_equiv` (fuzz-then-prove + concrete counterexamples), `OpaquePredicatePass`, `IndirectBranchResolvePass`, interleaved CFG $\leftrightarrow$ LLVM $\leftrightarrow$ Z3 recovery loop | **Complete** |
| **Phase 4** | Unicorn micro-emulation, trace-guided lifting, `ArenaPromotionPass`, `ConcolicExplorer` / concolic devirtualization primitives, TEB/PEB watchpoints, built-in differential testing, VM devirt test suite | **Complete** |
| **Phase 4.5** | Real-world malware hardening (Lumma Stealer, ANELLDR, Remus Stealer): sound Cone-of-Influence `Z3OpaquePred`, optimization-block & signed-tree `CFFUnflatten`, `SelectInst`/post-loop `.data` indirect jump recovery, Win32 `__stdcall` + synthetic IAT binding, caller stack args + `XMM0..15`, relocated-PE `verify_by_emulation` (`InputCase` API + `verify-emu` CLI), `pyproject.toml` | **Complete** |
| **Phase 5** | Vendored **Trail of Bits `CoBRA`** 36-pass MBA engine (`third_party/cobra`), narrowed `trunc` + loop-PHI LLVM IR detector, fail-closed Z3 `QF_BV` + exhaustive proof gate (exposing separate `spot_checked` vs. formal `verified`/`z3_proven` flags; never upgrading randomized spot checks to `verified=true` on Z3 timeout or when Z3 is disabled), `passes.CoBRAMBA` / `ir.cobra_simplify()` / `karyo.cobra_simplify()`, CLI `cobra-simplify` & `karyo-cli cobra-expr` | **Complete** |
| **Phase 6** | Replaced rigid black-box `devirtualize_vm` with composable VM analysis & VPC-sensitive concolic devirtualization primitives (`show_disassembly`, `find_bytes`, Unicorn TEB/PEB & write watchpoints, `StateExpr`, hybrid `NodeKey` + Python hooks, `ConcolicExplorer`, `promote_memory_arena`, `cleanup_split_phis`, `gs:`/`fs:` + `cpuid`/`rdtsc` COFF lowering, `wipe_ranges`), validated on synthetic direct-threaded rolling-key VMs and live AuraStealer `1.8.0 (x64-vm)`. | **Complete** |
| **Phase 6.1** | Fast-path Unicorn `break_on_pcs`/`watch_pcs` & GPR snapshots (`1,187x` bootstrap speedup), masked `find_pattern`, structured Zydis `OperandInfo` & `.pdata` entries, shared-cache `explore_concolic_batch`, generalized CFF `find_dispatchers`/`specialize_paths` (`PathSpecialize`), `PEPatcher` `memcpy`/`memmove`/`memset` stubs, P-Code oversized shift semantics & NOR/NAND mask normalization, end-to-end AuraStealer full-binary devirt (`117` fns) & VMProtect `3.0.9` (`x86`) devirt. | **Complete** |
| **Phase 6.2** | PE32/stripped prologue & direct-call function discovery, `Project.add_function`, filtered `triage`, `CFG.truncated`/`reachable_leaders`, `!karyo.va` provenance (preserved on direct 1-to-1 rewrites without post-pass guessing), structured IR read bindings (`IRBasicBlock`/`IRInstruction`/`IRValue`), 6 invariant-preserving IR mutation verbs (`fold_load_const`, `fold_table_load`, `replace_uses_with_const`, `erase_if_dead`, PHI-safe `replace_indirect_br`, `redirect_branch`) with stale-handle guards and applicability diagnostics, `__chkstk` stack-probe modeling + dynamic stack promotion, rich `resolve_indirect_jumps` diagnostics, GitHub Actions CI, and Docker-first packaging. | **Complete** |
| **Future (Deferred)** | Optional `idalib` bridge addon, Linux ELF support | **Deferred** |
