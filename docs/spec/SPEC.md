# Karyo — Architecture & Design Specification

**Version:** 0.2.2  
**Scope:** Standalone, headless, agent-first reverse engineering and deobfuscation framework for **Windows PE (PE32 / PE32+) x86 / x86-64** binaries.

---

## Android static frontend (optional Python package)

`karyo_android` is a separate, read-only frontend distributed in this tree. It does not import `_karyo_native`, create PE workspaces or execute code. An optional ARM analysis backend produces independent, verified LLVM text. All Windows-only invariants below refer to the original core.

- `analyze(path, *, metadata=None, member=None, symbol=None, va=None, mode=None, count=16, lift=False, unroll=0, native=False, decompile=False, inline_depth=0, arg_count=2, path_split=False, smt=False, limits=...)` returns a JSON-ready dict with `kind` (`elf`, `dex`, `apk`), `source`, `libraries`, `dex`, `il2cpp` and `warnings`. The container layer attaches `source` to each library and DEX. Sources are input paths or exact APK member names. No archive member is extracted to disk. `unroll`, `inline_depth`, nondefault `arg_count`, `native`, `decompile` and `smt` imply ARM lifting and are rejected without a selector. `path_split` requires `unroll>0` and is rejected otherwise.
- `elf.read_elf(data: bytes, *, symbol=None, va=None, mode=None, count=16, lift=False, unroll=0, native=False, decompile=False, inline_depth=0, arg_count=2, path_split=False, smt=False)` returns `abi` (Android ABI spelling), `bits`, `segments`, `needed`, `imports`, `exports`, `instructions`. `has_dynsym` records whether there was a dynamic symbol section. Instructions include `va`, `file_offset`, `size`, `mode`, `mnemonic`, `op_str`. File offsets are relative to the ELF, not to the APK. Symbol or virtual address selects a bounded linear listing. Only file-backed executable bytes are decoded. ARM32 requires evidence of instruction mode or an explicit `arm`/`thumb` choice.
- `dex.read_dex(data: bytes)` returns `version` (three digits), `classes` (defined descriptor strings), `methods` (defined methods with `class`, `name`, `descriptor`). Do not merge overloads, DEX files or ABIs.
- IL2CPP matches library and metadata by package membership or explicit user pairing only. Header recognition does not establish build identity or method addresses. Missing, ambiguous and unrecognized metadata must be distinguished.
- Readers raise `ValueError` for unsupported, malformed or over-limit input. The optional command `python -m karyo_android` emits a single JSON document by default on success and diagnostics on stderr with exit status 2 on input errors.
- `elf_patch.patch_elf(data: bytes, patches)` applies raw `(va, bytes)` replacements only inside a single file-backed `PT_LOAD` `filesz` range and returns new bytes; the input is unchanged. Reject unmapped, cross-segment, BSS-only, empty, oversized, overlapping or wrongly typed patches. `write_patched_elf(source, output, patches, overwrite=False)` writes a distinct output path atomically (same-directory temporary file, fsync, replace) and returns source/output hashes, size and per-patch file offsets. It does not relocate, rebuild symbols, validate patched control flow or execute code.

### ARM integer return projection

- With `lift=True` (or an advanced option), the selected library also contains `llvm_ir`. The CLI flag `--llvm` prints only this .ll module. A selector and complete return paths within the selected bytes are mandatory. Unsupported operations, missing targets, non-ARM inputs and truncated paths fail without returning partial IR.
- The IR function defaults to R0/R1 returning R0 (ARM/Thumb, `i32`) or X0/X1 returning X0 (AArch64, `i64`). `arg_count` 2..4 (ARM/Thumb) or 2..8 (AArch64) appends AAPCS argument registers R2/R3 or X2..X7 of the same integer width; the return register is unchanged. It projects an integer result, not an inferred C signature, a full state transition or replacement code. The incoming stack pointer and return address are symbolic, not extra integer inputs. Other incoming registers and flags are unknown. Do not substitute zero or LLVM `undef` for missing values.
- Decode little-endian ARM with SLEIGH, not assembly strings. Match instruction boundaries against the listing and follow reachable P-Code edges only. By default require an acyclic graph with no calls, a balanced stack and a return to the incoming link on every path. Unsigned/signed division and remainder are accepted only with a nonzero constant divisor; symbolic divisors, zero division, signed `INT_MIN / -1` overflow and symbolic dividends with a `-1` divisor fail closed. Reject non-stack accesses and unresolved results or conditions. Attach `!karyo.va` to terminators. Verify the LLVM module both before and after scalar optimization. No JIT, input execution or code generation in the reader.
- Only fixed private stack offsets in `[entry SP - 65536, entry SP)`, constant loads from file-backed non-writable ELF segments, unrelocated initial values of writable ELF segments (BSS zero-filled) and function-local scratch stores/loads in writable ELF segments are modeled. The overlay covers each `PT_LOAD` `memsz` range; zero-fill beyond `filesz` is addressable. Relocation targets from `.rela`/`.rel` sections and `DT_RELA`/`DT_REL`/`DT_JMPREL` dynamic tables are rejected for initial-value folding; packed RELR conservatively marks all writable segments relocated. Integer stores replace exactly their little-endian bytes. A narrower, wider or overlapping integer load requires every requested byte to be defined on every incoming path, or reads an unrelocated initial value only when none of the requested bytes has been written on any incoming path. The owning SSA `_join` retains the union of global byte may-write records: a byte is unknown unless every incoming path supplies an equal or PHI-mergeable IR byte value; differing fully defined bytes still merge in SSA. Joins, nested joins and single-predecessor copies must never turn may-written bytes back into never-written bytes. Reading an unknown may-written byte fails with the existing partial prior store rejection, never by filling a missing predecessor value from ELF/BSS. A later store restores readability only for the bytes it fully defines; partial coverage of a requested load still fails. Distinct never-written addresses retain unrelocated ELF/BSS initial-value reads. Register and stack joins and the join-free per-trace `_unroll` behavior are unchanged. Spilled symbolic addresses and unavailable registers can only be restored as intact values of the original width at the original offset, never read as integers or reconstructed from fragments. Read-only overlay loads fold when the address expression is constant or when a complete finite file-backed address set is proven as described below; writes to read-only segments, unmapped addresses, relocated initial reads, partial prior stores and heap/runtime memory fail closed.
- Internal `arm_ops.lower(builder, opcode: str, args: list, bits: int)` emits a single scalar P-Code value via llvmlite.ir. Inputs are LLVM integers in operand order. The output is an integer of exactly the requested bit width. Reject unsupported operations with ValueError. Control flow, memory, registers and the public API are owned by the lifter, not by the integer operators.
- `unroll=N` (`0..64`) keeps the default acyclic mode at zero: `unroll=0` still rejects cycles. A positive bound limits visits per basic block on each trace within the existing fixed-stack/listing limits. Without `path_split`, conditions and indirect targets encountered on a cyclic graph must be statically determined. Cyclic graphs may contain complete proven sets of at most 8 `BRANCHIND` targets under the dispatch contract below. This extends existing options, with no new public API.
- `path_split=True` requires `unroll>0`. On a cyclic graph, a symbolic `CBRANCH` forks into two independent path traces and remains a symbolic `br i1`. Each real conditional edge specializes only state entries holding an exactly proven SSA value: its boolean truth value, or an integer equated to a literal LLVM constant on the equality-holding edge (`eq` taken or `ne` fallthrough, either operand order). Facts pass through lossless `zext`/`sext` and `i1` XOR/not, including copied flags and unique temporaries. Only on actual symbolic `CBRANCH` child paths, LLVM `i1` AND=true proves both operands true and OR=false proves both operands false, nesting through those existing wrappers and literal `eq`/`ne` facts. AND=false and OR=true do not determine either operand; this is not arbitrary integer bitwise inversion and leaves `BRANCHIND` unchanged. A general nonzero integer is not assumed to be one; truncation never proves unknown high bits of a wider view. No arbitrary arithmetic inversion or inequality-range inference is added. A symbolic complete finite `BRANCHIND` target requires this option and forks all proven candidates via integer-equality `br i1` dispatch. Each trace has independent visits and state. On a symbolic indirect edge, only state entries holding the exact same SSA value as the compared target are specialized to that edge's proven address; this includes SLEIGH PC copies, never unknown high bits of a narrower register view. Subsequent writes replace those values normally. The existing global budgets of 1024 emitted LLVM blocks (including dispatch-chain blocks), 100000 operations and 500000 shared LLVM-probe/edge-fact work units are shared across all traces, not reset per candidate. All pending fact processing, fact derivation and state-entry processing consume the same work counter as LLVM prefix probes. Any over-limit or infinite trace, unbounded exit or budget exhaustion raises `ValueError` for the entire invocation, with no partial IR. These local equalities do not add SMT constraints, general infeasible-path proofs, new CFG targets or loop invariants. More flag-driven constant addresses inside handlers can be supported, but other actually infeasible over-limit traces can still conservatively reject the invocation. Acyclic lifting and the default cycle rejection are unchanged.
- `inline_depth=N` (`0..8`) enables bounded local direct calls on ARM32/Thumb/AArch64 plus local indirect calls with a proven singleton target. Each call site has an independent CFG context; the callee must lie inside the selected listing, restore SP and return to the saved call-site continuation. With symbol selection and `inline_depth>0`, listing decode extends beyond the symbol `st_size` up to `count` or the executable mapping boundary; VA selection remains count-bounded. Unknown or multi-target indirect calls, external calls, budget exhaustion and over-depth calls fail closed. Possible global writes across these inlined callees obey the same byte-level may-write and fail-closed join rules as direct stores. This does not add per-predecessor initial-value filling, full cross-function ABI or global runtime-state modeling, external memory, a general call graph or general all-path equivalence solving.
- Indirect jumps do not require inlining. A bounded, reachability-aware P-Code analysis propagates finite integer sets across reachable basic-block edges. A join unions alternatives only for bindings defined on every incoming path. Each binding contains at most 8 distinct values; a larger set or an unknown input normally makes the whole binding unknown, never a truncated set. The sole unknown-operand transfer is `INT_AND` with exactly one unknown integer and one proven finite mask set: enumerate every submask of every mask at the output width and retain their complete union only when it has at most 8 values, charging each enumerated candidate to the shared work budget. This includes zero, sparse and high-bit masks in either operand position, not an interval guessed from a table's length. Two finite operands retain their existing exact Cartesian evaluation; other unknown-operand operations remain unknown. The existing address-constant scalar subset is evaluated over bounded operand combinations with width masking, not by interpreting target code. Register/unique-space writes invalidate overlapping views and instruction boundaries discard unique temporaries. `CALL`/`CALLIND` callee edges receive the proven integer constants still present at the call site, merging all incoming edges of the same physical callee into a complete union of at most 8 values only for bindings defined on every incoming path. With explicit `inline_depth=1..8`, local direct `CALL` or complete singleton local `CALLIND` with a distinct listed `IMARK` continuation forwards the current callee integer facts only along matched `RETURN` edges, using a bounded physical-callsite stack. Every context still shares the physical block incoming environment and its complete at-most-8-value joins, including late unknown/backedge revocation of indirect, LOAD and mode proofs. Default depth zero and unknown, multiple, nonlocal or target-equals-continuation calls still clear continuation facts. A modeled callee without a return does not make its continuation reachable. This routes integer facts without restoring old caller values, assuming saved registers or introducing ABI return summaries. Physical/context states and all work share the existing budgets, while Graph/lifter still enforce inline depth, return-link, SP and ISA checks before any output. No new public API, full cross-function ABI or stack arguments are added. `CALLOTHER` clears integer facts by default. Only the exact SLEIGH `setISAMode()` form (no output, exactly one constant userop-ID input named `setISAMode`, no other parameters) preserves them when the same finite-set analysis proves the complete TB value set equals the listing's fixed ISA bit: `{0}` for ARM or `{1}` for Thumb. Graph construction and lifting share the proven P-Code indices, revoking stale proofs at late incoming edges or backedges. Outside the matched-return exception, missing mode context, missing/unknown/mixed/mismatched TB, overlapping writes and unknown userops still invalidate facts and cause non-return paths to fail closed; `call_site` is not a blanket exemption. Returns retain the existing symbolic-link exception. With explicit inlining, the exact mode-effect form in the same real IMARK as a matched RETURN may forward the callee's current integer facts when TB is unavailable or its complete set is {0,1}; this is not recorded as a fixed-ISA proof. The final lifter still verifies the saved call-site link and SP before publishing any result. Known wrong TB, unmatched or mixed-root returns, other instruction/effect shapes and depth zero remain conservative, and unmodeled callee edges cannot borrow an enclosing return context. The scalar subset adds exact `INT_EQUAL`/`INT_NOTEQUAL` only for two known finite operands, never guessing unknown comparisons. This projects integer results, not full mode state or cross-mode/mixed-ISA listings. All discovered local indirect edges are retained during the fixed point, even after a target becomes unknown. A resolved target set must be nonempty and every value must exactly identify an instruction boundary in the selected listing. Internally `arm_constants.analyze_constants(ops, marks, *, overlay=None, isa_mode=None)` returns `ConstantFacts` with `indirect` (P-Code-index to sorted destination-index tuples, including singleton tuples), `loads` (P-Code-index to sorted `(address, unsigned_value)` tuples), and `mode_effects: set[int]` (proven mode-preserving `CALLOTHER` P-Code indices). The internal `isa_mode=(TB_var, expected_bit)` context fixes ARM to 0 or Thumb to 1; omitting it makes every `CALLOTHER` clear integer facts. This shares the existing evaluator, not a second mode evaluator or public API. Analysis is bounded to 8192 blocks and 500000 operation/state/value-combination/table-byte work units.
- On an acyclic graph, a proven multi-target `BRANCHIND` becomes explicit integer-equality `br i1` dispatch, retaining the actual target value and all candidate destinations. The final alternative is exhaustive by the proven finite set, not an invented default target. All emitted terminators carry `!karyo.va` and edge-specific predecessors feed SSA joins. The 1024 emitted-block limit includes dispatch blocks. With `unroll>0`, cyclic graphs may also contain a complete proven set of at most 8 `BRANCHIND` targets. On every arrival at a dispatch point, first use the shared LLVM-prefix static probe to prove whether the actual SSA target is constant. If constant, follow only its matching proven candidate, never the first or last candidate by guesswork. If still symbolic, require `path_split=True` and split all candidates into independent path traces using `br i1` chains comparing the original actual integer target for equality, not candidate ordinals. Singleton cyclic jumps are unchanged; symbolic `CBRANCH` edges use only the bounded exact facts above. Missing definitions, unresolved or out-of-listing alternatives and limits fail closed with no partial IR. No target is guessed from listing order, predecessor selection or argument values. This does not prove general loop invariants or perform arbitrary target-set recovery.
- A RAM `LOAD` of 1, 2, 4 or 8 bytes may supply finite constants only when its address already has a complete set of at most 8 values and every candidate byte is uniquely mapped, file-backed, read-only and unrelocated in the ELF overlay. Unknown addresses, any invalid candidate, writable initial values, BSS-only bytes and address-width wrap invalidate the entire load fact; candidates are never truncated. Entries are decoded little-endian as unsigned integers, with relative offsets/sign extension handled by the same existing scalar P-Code subset. At the fixed point, stale load facts are revoked on newly unknown incoming paths. The lifter lowers proven table reads to integer equality/selects on the actual SSA address, with an exhaustive final alternative, not host memory or an invented index bound. Normal constant/BSS/scratch loads keep their existing contract. Only a direct-only graph with no `CALLOTHER`, `LOAD` or indirect transfers bypasses constant analysis. A mode-only graph must still compute proof indices under the same block/work budgets. Cyclic multi-target dispatch requires the positive-unroll and per-arrival probe/path-splitting contract above. Multi-target `CALLIND`, unmodeled ISA effects, symbolic indexes without a proven finite domain and relocation-symbol resolution remain unsupported. The read-only-table, masking and completeness rules are unchanged.
- `native=True` replaces `llvm_ir` with simplified text from `analyze_projection` and adds a JSON-ready `native` report with `triple`, `before`, `after`, `input_blocks` and `dispatcher_candidates`. It requires a matching `_karyo_native` with `analyze_android_ir`; absence is an error, not a silent fallback. `decompile=True` adds `pseudocode` rendered from the final verified `llvm_ir` by `arm_pseudocode.render_pseudocode`; unsupported operations or side effects raise ValueError. CLI `--decompile` and `--llvm` are mutually exclusive; omitting both keeps JSON output.
- `emit_android_object(llvm_ir)` returns relocatable ELF object bytes for a validated Android ARM projection via `_karyo_native.emit_android_object`. It emits only the projected integer function for AArch64/ARM/Thumb triples; it does not link, relocate into an image, repackage an APK or execute code. A missing binding or invalid IR raises ValueError.
- `patch_elf(data, patches)` applies validated raw byte patches only within unique file-backed `PT_LOAD` `filesz` ranges and returns a new `bytes`; `write_patched_elf(source, output, patches, *, overwrite=False)` atomically writes a patched ELF copy with SHA-256 and per-patch offset records.
- `replace_apk_library(source, output, member, patches, *, overwrite=False, compression=ZIP_DEFLATED)` rebuilds an APK atomically, replacing one library member with the validated `patch_elf` result while preserving other entries and ZIP metadata. Only `ZIP_STORED`/`ZIP_DEFLATED` and unique member names are accepted; encrypted, duplicate, missing or unsupported entries fail closed. It does not sign, align, relocate, rebuild symbols or execute target code.
- `solve_projection(llvm_ir, *, constraints=(), timeout_ms=2000)` and `find_input_for_return(llvm_ir, target, *, constraints=(), timeout_ms=2000)` use optional `z3-solver` (`arm-smt`) to encode one verified LLVM integer projection as bounded bit-vector paths. Constraints include `x0 == 4`, `return == 12` or `('return', 12)`. Results are JSON-ready `{status, model, path, bits}` with only AAPCS arguments in `model`; `render_model(result)` prints hex assignments. Cyclic graphs, unsupported instructions/effects, solver timeouts and unknown results raise ValueError. Supported `add nuw`/`add nsw` flags add explicit zero-extended/signed-extended no-overflow obligations checked under argument-only assumptions and the instruction's reachable path prefix before return filtering; they are never discarded as ordinary modular addition. Other unsupported poison flags still fail closed. No target or IR execution.
- `verify_projection(reference_ir, candidate_ir, *, constraints=(), timeout_ms=2000, emulate=False, max_instructions=4096)` compares integer return projections using shared positional inputs and the same bounded SMT encoder. Matching argument/return widths and target triples are required. Only reference argument constraints are accepted, never return constraints that could hide a mismatch. It returns `{status, bits, paths, counterexample, regressions}`, where status is `equivalent` or `different`; every feasible path intersection supplies a regression model and differing returns supply a concrete counterexample. Infeasible preconditions, undefined arithmetic, unsupported IR, path/operation limits, timeouts and unknown results fail closed. `emulate=True` additionally checks both offline-emitted projections against SMT return values for each regression input; numeric checks are not the equivalence proof. `native=True, smt=True` gates native cleanup with this static comparison and adds `smt_equivalence`; no numeric emulation is enabled in the reader.
- `read_elf` returns `relocations`, a sorted deduplicated list of dynamic relocation entries from `.rela`/`.rel` sections and `DT_RELA`/`DT_REL`/`DT_JMPREL` with `{va, type, symbol, name, kind}`; GOT/COPY type numbers resolve `name` through `.dynsym` indexes and set `kind` to `got` or `copy`, otherwise `other`. Packed RELR entries are not expanded individually. Relocation targets remain rejected for initial-value folding in the overlay.
- `emulate_projection(llvm_ir, *, args=(), max_instructions=4096, stack_size=4096, stdin=())` is an opt-in `.[arm-emu]` (`unicorn`) bounded numeric check for one verified acyclic LLVM integer projection. It emits AArch64/ARM/Thumb ELF `.text` offline through `_karyo_native.emit_android_object` and maps only RX emitted code, an RX return sentinel page and a separate RW private stack. ELF32/64 are accepted; text relocations and allocated data dependencies are rejected, while unmapped unwind metadata is discarded. It enforces AAPCS arguments, logical memory bounds, balanced return to the sentinel and instruction/option limits. Nonempty `stdin`, globals, external calls, cycles and target sample bytes are rejected. Budget exhaustion never returns a partial register result. JSON-ready `{status, return, bits, instructions}` reports actual executed instructions, not the budget. Off by default, no JIT.

- Both native cleanup and object emission normalize switches synthesized by `SimplifyCFG` back to branches using LLVM's standard `LowerSwitchPass` before output validation. The accepted input remains the scalar branch/return subset; caller-supplied switches, unsupported instructions and undefined operands are still rejected. Rejected opcodes are included in validation diagnostics.

### Native ARM projection analysis

- The optional C++ entry point `karyo::android::analyze_projection` (nanobind: `_karyo_native.analyze_android_ir`) consumes verified textual ARM projections. It never routes Android through a PE `Project`, stamps a Windows data layout or invents an x86 `Arch`. The caller supplies one defined integer function with 2..4 (ARM32/Thumb) or 2..8 (AArch64) same-width arguments, the exact Android triple and matching word width. Only scalar integer operations, selected pure LLVM integer intrinsics, branches and returns are accepted. Globals, indirect calls, memory, explicit undef/poison operands, unreachable blocks and cycles are rejected.
- The input report retains the structured CFG/SSA, terminator VA metadata, input and output metrics, and integer-PHI dispatcher candidates. Candidates are hints, not VM identification. Karyo branch propagation and MBA simplification precede target-independent SCCP, CFG simplification and DCE. Verify again before returning simplified LLVM text. The projection envelope is 16 MiB of text, 1,024 blocks and 100,000 instructions. No code generation or execution.
- `karyo::android::emit_object` (nanobind: `_karyo_native.emit_android_object`) revalidates and simplifies the projection, creates the AArch64 or ARM target machine from the module triple, sets the target data layout, and emits a PIC relocatable ELF object through LLVM's object-file pipeline. No linking, APK repackaging or execution.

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
 ├── karyo_emulator    (emulator.cpp + Unicorn)
 ├── karyo_patcher     (pe_patcher.cpp, pe_runtime_stubs.cpp)
 ├── karyo_workspace   (workspace.cpp + SQLite3/zstd)
 └── karyo_ir_analysis (read-only IR analysis)
      └── karyo_smt    (read-only Bitwuzla SMT)
           └── karyo_passes (lifter, COFF, 27 passes, CoBRA, ir_verbs)
                ├── karyo_concolic (+ karyo_emulator)
                └── karyo_trace_lifter (+ karyo_emulator)
                     └── karyo_project (+ patcher, workspace, emulator)
```

### Module & File Layout
- **`karyo_base`:** `overlay`, `pe_image`, `coff_symbols`, `win32_abi_db` (+ `win32_abi_db_table.inc`), `disasm`, `func_summary`, `sleigh_engine`, `pcode_normalize`, `x86_semantics`, `pcode_lowering`, `intrinsics`.
- **`karyo_ir_analysis`:** `ir_semantics.{hpp,cpp}`, `alloca_analysis.{hpp,cpp}` (`classify_alloca_ptr_escapes`, canonical `!karyo.local_frame` codec), `finite_domain.{hpp,cpp}`, `iat_binding.{hpp,cpp}`, `lut_synth.{hpp,cpp}`, `ir_diagnostics.hpp` + `ir_diag_{sites,memory,loads}.cpp`.
- **`karyo_smt`:** `smt_ir_eval.{hpp,cpp}`, `src/smt/`: `smt_internal.hpp`, `cone_slice.cpp`, `concrete_eval.cpp`, `translator.cpp`, `verify_equiv.cpp`, `opaque_predicates.cpp`, `branch_comparisons.cpp`, `indirect_branches.cpp`.
- **`karyo_passes`:**
  - Lifter & top-level: `src/lifter/{lifted_module,llvm_lifter,coff_codegen}.cpp`, `llvm_passes.cpp`, `ir_verbs.cpp`, `cobra_mba.cpp`.
  - `src/passes/`: `overlay_fold.cpp`, `stack_arena_promote.cpp`, `forward_alloca_loads.cpp`, `dead_alloca_stores.cpp`, `dead_alloca.cpp`, `fold_luts.cpp`, `fold_luts_analysis.cpp`, `fold_luts_fusion.cpp`, `localize_stack_frame.cpp`, `attach_provenance_allocas.cpp`, `compact_stack_frame.cpp`, `scalarize_allocas.cpp`.
  - `src/passes/` (cont.): `branch_cond_prop.cpp`, `branch_cond_prop_{cones,cfg}.cpp`, `mba_simplify.cpp`, `mba_split_limbs_and_ivs.cpp`, `reg_phi_passes.cpp`, `path_specialize.cpp`, `finite_set_prop.cpp`, `cone_eval.cpp`, `flag_compare_fold.cpp`, `ir_cleanup_passes.cpp`, `cfg_rewrite.cpp`, `indirect_branch_pass.cpp`, `opaque_predicate_pass.cpp`, `branch_comparison_pass.cpp`, `region_slice.cpp`, `loop_invariants.cpp`.
- **`karyo_concolic` (`src/concolic/`):** `value_graph`, `eval_state`, `value_facts`, `eval_walk_env`, `block_eval`, `block_eval_mem`, `eval_walk`, `eval_walk_{join,calls}`, `eval_lift`, `state`, `post_opt`, `site_probe`, `explorer`.
- **`karyo_trace_lifter` (`src/trace/`):** `pcode_cache`, `stepper`, `observers`, `taint_lift`, `concrete_oracle` — cached flat-POD SLEIGH P-Code concrete observer, lazy-taint straight-line LLVM trace slicer (`!karyo.trace_slice`), and COW 4KB-page perturbation oracle (`ConcreteForkOracle`).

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
   - **Dual ABIs:** Recovered Win64 (`rcx/rdx/r8/r9`, `xmm0-3`, `rax`/`xmm0`) or x86 `cdecl`/`stdcall`/`fastcall`; or `karyo.raw_state_abi` struct (caller slots above `kLiftedEntryStackOff` load `state[sp_state_slot(arch)]`).

### 4.4 LLVM Deobfuscation Passes & Helpers
`include/karyo/llvm_passes.hpp` registers **27 NewPM module passes** (`<key=val;...>` params) plus LLVM 19 pass plugins (`load_pass_plugin` / `loaded_pass_plugins` → `PassPluginInfo`, registered before `register*Analyses`).
- `LiftedModule::run_passes` disables SLP/loop vectorization and interleaving unless explicitly named, and normalizes bare `instcombine` to `instcombine<max-iterations=8;no-verify-fixpoint>`.
- Removed legacy names: `cobra-simplify` (use `cobra_mba`), `promote_vm_context` (use `promote_memory_arena`).

#### Registered NewPM Module Passes (27)

| Pass (`name<params>`) | Contract & Soundness Boundary |
| :--- | :--- |
| `overlay_fold<trust_const=0\|1>` | Folds `addrspace(1)` constant, 2-const `select`, and 1-const/1-alloca `select` loads via `OverlayMap`. Fails closed on aliasing `TargetWriteSummary` writes/unmarked calls (exempts `karyo.preserves_const_overlay`); `trust_const=1` bypasses dynamic barriers only. |
| `fold_luts<max_combos=N;trust_const=0\|1>` | Synthesizes 0–4 input `Constant`-overlay LUTs (`fold_luts_analysis.cpp`, `lut_synth.cpp`; default `max_combos=65536`, `DominatorTree` + poison + write-guarded) and fuses bit-parallel/digit-lane/slice/equality ops (`fold_luts_fusion.cpp`). Run before `gvn`/`instcombine`/`default<O3>`. |
| `stack_promote` | Promotes constant-offset `rsp`/`esp`-relative slots (incl. aligned prologues) to `addrspace(0)` allocas. Lowers `karyo.raw_state_abi` caller slots via `state[sp_state_slot(arch)]` into `addrspace(1)`. |
| `partial_reg_cleanup` | Simplifies x86 bitmask and shift idioms from partial register writes. |
| `path_specialize<max_hops=N;max_iters=N>` | Specializes incoming arithmetic/`select` trees and pure merge blocks at high-fan-in state-PHI hubs (`DispatcherInfo`) into direct CFG branches. |
| `mba_simplify` | CFG-preserving MBA/algebraic peepholes: odd-affine IVs, PHI-pair cancellation (`freeze_cone`-guarded), sign-bit range checks, 2-limb `ADD+ADC` & split-mul recombination, narrowed mul, `select`-linear merging, product parity. |
| `branch_cond_prop` | Lowers constant-`select` switches, inverts narrow-domain `icmp eq/ne` (`2..256`), simplifies `{0,1}` branches/`trunc i1`, lowers dead-arm `select`-ptr stores, specializes dominating subtrees/edge PHIs/loop exits, threads diamonds (`ir_semantics` + `freeze_cone` safe). |
| `finite_set_prop` | Forward lattice combining finite sets ($\le 8$ constants), unbounded `KnownBits`, and undef/poison tracking to fold constants and remove safe `FreezeInst`s. |
| `flag_compare_fold` | Folds `SF xor OF` into a single signed compare when proved via `cone_eval` (poison-as-either-value, `ssub.with.overflow` sign-bit tests). Schedule after `default<O3>`. |
| `cobra_mba<verify_smt;max_vars;min_ast_size;total_timeout_ms;max_exprs>` | Vendored CoBRA 36-pass MBA solver (linear/polynomial/mixed/narrowed `trunc`) with overshift guards, leaf-dominance checks, and optional Bitwuzla/exhaustive verification. |
| `smt_opaque_pred<timeout_ms=N>` | Folds provably constant `i1` branch conditions from read-only `SmtEngine::find_opaque_predicates`. |
| `smt_branch_cmp<timeout_ms=N>` | Lowers 2-case `unreachable`-default switches and rewrites proven `i1` predicates (outside `collect_freeze_cone`) via `SmtEngine::find_branch_comparisons` to single `icmp` or modular range checks. |
| `smt_indirect_br<max_targets=N;timeout_ms=N>` | Rewrites complete `@karyo.jump_indirect` sites (`!karyo.va` lookup via `ir::block_entry_va`) into `SwitchInst`s using `cfg_rewrite` with pre-mutation dominance and PHI validation. |
| `cleanup_split_phis` | Collapses split 32/64-bit masked PHIs/`select`s, closed PHI+`select` cycles (`i1..i128`/ptr), and correlated 2-pred loop backedge PHI groups into a shared `i1` PHI + header `select`s. |
| `forward_alloca_loads` | Escape-aware cross-block monotonic fixpoint byte-granular forwarding for static allocas (provenance-narrowed `as(1)` clobbers, poison-safe `select`s), plus intra-block same-base `as(1)` forwarding/CSE. |
| `dead_alloca_stores` | $O(N)$ post-order byte-granular DSE for static allocas, incl. escaped frames via `ptr_may_alias_escaped_alloca` and narrowed `as(1)` read intervals. |
| `dead_alloca` | Backward-reachability + `PostDominatorTree` elimination of non-escaping static allocas in dead dynamic-GEP RMW cycles. |
| `localize_stack_frame` | Rewrites synthetic `!karyo.local_frame` `IntToPtr`s, guarded stack `select`s, and provenance-proven `inttoptr`s (bounds-checked) onto local `addrspace(0)` allocas, preserving `clobber_range` barriers. |
| `compact_stack_frame` | Splits frame (`!karyo.local_frame` / `%karyo_cstack*`) into minimal aligned escaped slice (`max(16, align)`) and private slice (`%karyo_cstack_priv`); drops dead self-stores/ret pushes, fails closed on unbounded escapes. |
| `scalarize_allocas<max_bytes=N;assume_isolated_slots=0\|1>` | Splits overlapping `i128`/`<2 x i64>`, lowers 2-arm `select ptr`, splits disjoint constant-offset clusters, and scalarizes small byte allocas. Default `0` demands zero exposure/aliasing; opt-in `1` splits non-blocked `ptrtoint`-escaped slots. |
| `prune_dead_clobber_ranges` | Erases `@karyo.intrinsic.clobber_range` barriers on non-escaping static allocas with no overlapping loads. |
| `prune_covered_switches` | Prunes unreachable defaults from switches provably covered by static finite-domain analysis. |
| `canonicalize_constant_calls` | Rewrites `call inttoptr (<VA> to ptr)` into named `@sub_<va>` calls recorded in `!karyo.extern_syms`. |
| `strip_dead_timing` | Opt-in erasure of unused `rdtsc`, `rdtscp`, and `cpuid` calls (keeps live calls intact against GVN CSE). |
| `strip_site_bundles` | Strips internal `"karyo.ret"`, `"karyo.rsp"`, and `"karyo.regs"` call operand bundles (also run before COFF emission). |
| `stub_open_sites_for_preview<zero_clobber_regs=0\|1>` | Opt-in preview pass replacing live `jump_indirect`/`unexplored` with stub calls + `ret` (and optionally zeroing `clobber_reg.*`), tagging `!karyo.preview_stubbed` to block production COFF/patching/emulation. |
| `prove_loop_invariants<max_loop_blocks=N;max_iters=N>` | Greatest-fixpoint Hoare prover over natural loops: slices bodies via `extract_block_region`, assumes dominating non-undef/poison header PHIs, checks `TargetWriteSummary`, shrinks monotonically until convergence, replaces proven PHIs. |

#### Standalone Programmatic Helpers
- **`promote_memory_arena`** (`stack_arena_promote.cpp`): Promotes `[base_va, base_va + size)` arenas into `addrspace(0)` allocas; fails closed on aliasing `as(1)` ops/calls unless `assume_isolated=true`.
- **`extract_block_region` / `LiftedModule::extract_region`** (`region_slice.cpp`): Read-only single-entry slicer promoting live-ins to plain conservative params, preserving `!karyo.va`, `!karyo.extern_syms`, `!karyo.image_bounds`, and `!karyo.preview_stubbed`, returning a verified `LiftedModule`.

### 4.4b Composable VM Analysis & Concolic Devirtualization

#### Pure-P-Code Engine (`src/concolic/`)
- **`value_graph`:** Hash-consed pure-P-Code DAG (≤128-bit int/vec) with algebraic canonicalization via single-owner `eval_pure_pcode_op`.
- **`eval_state`:** Byte-granular CoW pages (64B regs, 256B mem) with SP/IAT provenance; separates `has_written_mem` (blocks folding on `Opaque`) from `has_defined_mem` (ignores bulk-clobbered `Opaque` in arg scans).
- **`value_facts`:** Vectorized finite-domain reasoner (≤4,096 combos) with `KnownBits` leaves and correlation-preserving `apart`/`decided_by`/`with_known`.
- **`state`:** `ConcolicStateView`/`Proxy` (`pc()`, `from_va()`), shared `CachedBlock` cache, `x86_reg_layout.hpp`, and `StateExpr`/`NodeKey`.
- **`block_eval` + `block_eval_mem`:** Pure-P-Code block evaluator with `ValueGraph`+`UnknownOrigin` stack aliasing, atomics, x87/SSE/AVX, guarded `div`/`idiv`, and `SpecialInsnKind`s.
- **`eval_walk` + `eval_walk_{join,calls,env}`:** Min-depth topological worklist with `WayPhi` diamond joins, `Part` write splitting, loop `MergePhi` convergence + replay, `is_pending` frontier, `func_summary`, ABI/IAT boundaries, and live site injection/recovery.
- **`eval_lift`:** Direct-SSA lifter (no `%karyo_regs`), Win64 arg trim, lazy `%karyo_cstack`, guarded `kImageLoad` trampolines, `karyo.preserves_const_overlay`, and `"karyo.ret"`/`"karyo.rsp"`/`"karyo.regs"` bundles.
- **`post_opt` & `site_probe`:** `ConcolicPostOptimizer` delegates compaction to `passes::compact_stack_frame_in_func` (`Full`/`Minimal`/`RegsOnly`/`None`), returning `PostOptResult` with `!karyo.local_frame` sync.
- **`explorer`:** Facade for `explore_concolic`, `resume`/`ConcolicSession`, and `explore_concolic_batch` with zero-copy raw-lift handoff, lazy re-lift, `dirty_blocks` mapping, and linear-chain coalescing.

#### `ConcolicOptions` / Python `ConcolicConfig` (7 Orthogonal Sub-Specs)
- **`fork_policy`:** `fork_on_setcc`, `fork_two_val_loads`, `setcc_ranges`.
- **`memory`:** `writable_image` (`"file"|"unknown"`), `symbolic_store_invalidates_{writable,stack}`, `MemoryArenaSpec` list.
- **`node_key`:** Deduplication controls, incl. `hash_regs_in_ranges`.
- **`call_boundary`:** `CallBoundarySpec` (below).
- **`budgets`:** `max_node_splits`, `max_concrete_loop_iters` (no split-0 tie-back); caps emit `@karyo.intrinsic.unexplored` + `unreachable`.
- **`indirect`:** `finite_domain`, `image_loads_in_walk` (default `true`), `max_rounds`, `max_refine_blocks` (default `16384` post-coalesce, `0` = uncapped), `recover_rsp_on_resume`, `recover_regs` (`false`), `refine_fold_luts` (`false`), `use_smt` (`smt_timeout_ms`, `smt_max_blocks`).
- **`post_opt`:** `level` (`"full"|"minimal"|"regs_only"|"none"`), `fold_luts_before_gvn`, `attach_dynamic_arena_accesses`, `keep_site_bundles`.
- **Top-level:** `initial_reg_policy` (`"symbolic"|"zero"`, non-args via `@karyo.intrinsic.entry_reg`), `concrete_tsc` (fixes `rdtsc`/`rdtscp`), and `concrete_cpuid` (`CpuidMap`, exact `(leaf, subleaf)` precedence, fail-closed on symbolic `ECX`).

#### `MemoryArenaSpec` & Scratch Semantics
- Declares function-local `addrspace(0)` scratch copies initialized at entry with **no writeback** to `addrspace(1)` at calls/`ret`.
- `thread_private` defaults to `false` (preserves `LOCK`ed RMWs).
- `assume_isolated` defaults to `false`; `promote_all_arenas` fails closed on aliasing unpromoted `addrspace(1)` ops/calls unless opted in.
- Paired with `ValueGraph`+`UnknownOrigin` stack-alias filtering and escaped local-stack atomic RMW gating.

#### `CallBoundarySpec`, `CallEffect` & Win32 ABI DB
- **Scope:** `entry_end_va`, most-specific `internal_ranges`/`external_ranges`, `auto_inline_max_insns`, `defer_vas` (open `target_kind == "deferred"` sites).
- **Overrides:** `callee_effects` (`VA -> CallEffect | (name, arity[, pop])`, seeded via `Project::iat_callee_effects`) and exact-VA `site_effects` (indirect calls/tail-jmps).
- **Arity inference:** `max_inferred_call_arity` (`0` → `32`), `has_defined_mem` scanning (summarized Win64 observes `Opaque` within `x64_max_stack_args`), Win64 indirect min `4`, trailing clobber/`EntryReg` trim for arity `<= 4`.
- **Policies & ABI:** `custom_call_effect_fn`/`custom_call_fn`, `clobber_constant_memory` (auto-on for protect/write-mem and unknown indirect calls), `auto_noop_security_cookie`, `speculative_indirect_tail_calls`, x86 `cdecl`/`stdcall`/`thiscall`/`fastcall`, `is_variadic`, 64-bit `ret_bits`, `noreturn_vas`, `int 29h` → `fastfail`, `force_succ`, `gs:`/`fs:` TEB/PEB, `cpuid`/`rdtsc`/ring-0 fallbacks.
- **`win32_abi_db`:** Generated `constexpr` table (`src/win32_abi_db_table.inc` from Win32Metadata, WDKMetadata, MinGW-w64) covering ~33k Win32/WDK/NTDLL/CRT exports.

#### Resumable `ConcolicSession` & `ConcolicReport`
- Single-shot live resume (`ConcolicExplorer::resume` / `res.session.resume(...)`, tracking `session.consumed`) applies `site_targets`, `prune_dead_sites`, `resume_ir` (`!karyo.site`), and `"karyo.rsp"`/`"karyo.regs"` recovery on the live graph without re-exploring prefixes.
- Pre-recovery `site.state_snapshot` cycle-ancestor check protects `compat` from tentative constants; `probe_resume_ir_state` opts out.
- `ConcolicReport`: `places`, `edges`, `unresolved_sites`, `dirty_blocks`, `vm_exits` reconciled 1:1 with `ret_sites` and `jump_indirect_sites` (`insn_va`, `block_va`, `xfer_kind`: `"jmp"|"call"|"ret"|"tail_call"`), `unknown_apis` (Python `UserWarning`), `resolved_indirect`, `first_vip_lost_va`, `first_rsp_lost_va`, `walk_profile`.
- Unknown `[RSP]` returns, open `@karyo.jump_indirect`, and closed `.swdef`/`.fswdef` defaults terminate with `@llvm.trap()` + `unreachable`.

#### `MicroEmulator` (Unicorn JIT)
- Coalesced W^X mapping with ordered last-writer-wins `protect_ranges` (`"rwx"|"r-x"|"rw-"|"r--"|"---"`), 32-bit GDT `FS` TEB, `map_teb_peb`, and `noreturn` IAT halting via `lookup_win32_api`.
- `break_on_pcs`, hit-counted `break_on_pc_hits` (`BreakpointHitSpec`), non-stopping `watch_pcs` (`BreakpointHit` GPR/`XMM` snapshots), `watch_write_ranges` (`mem_writes`), `watch_read_ranges` (`mem_reads`), `stop_after_indirect_jumps`, and `CpuidMap` parity with concolic.
- `trace_truncated` signals the 250,000-entry `executed_pcs` cap; `fast_forward=True` skips global `UC_HOOK_BLOCK` and relies on Unicorn's native instruction-count limit for maximum JIT fast-forwarding into `TraceSnapshot`.

#### `TraceLifter` & `ConcreteForkOracle` (`src/trace/`)
- **Shared flat P-Code cache (`PCodeTraceCache`):** Lazily lifts, normalizes, and block-DCEs (`eliminate_dead_pcode_ops`) straight-line blocks into flat POD `FlatOp` arrays, sharing `eval_pure_pcode_op`/`eval_pure_pcode_op_apint` and `lower_pure_pcode_op` as the single semantic source of truth.
- **Concrete observer (`TraceLifter::observe`):** Pure concrete stepping (~3.5M x86 insns/s warm) with zero LLVM allocation, built-in `ShiftSample` (including source operand `src`) / `MulCluster` / `pc_hit_counts` / `MemAccessSummary` aggregation, optional `perturbations` for differential observation, and event-masked `TraceObserverSpec` callbacks.
- **Lazy-taint trace slicer (`TraceLifter::lift_trace`):** Emits straight-line LLVM IR only on tainted dataflow cones (byte-granular register/unique/memory taint composition, branchless `select` for tainted intra-instruction `CMOVcc`, immediate or delayed `at_step`/`at_pc` `Reg`/`Mem` injections, end-of-trace or mid-trace `RegAtPc`/`MemAtPc` captures, `BranchPolicy::{FreezeConcrete,AssertGuard,WarnAndFreeze,StopOnSymBranch}`, `MemoryTaintPolicy::{ConcreteAddrOnly,TrackByteRange}`), optionally optimized via `instcombine<max-iterations=8;no-verify-fixpoint>,simplifycfg,dce,adce`, and tagged with `!karyo.trace_slice`.
- **COW concrete oracle & slice verifier (`ConcreteForkOracle`, `eval_trace_slice`, `verify_trace_slice_against_oracle`):** 4KB copy-on-write paged working memory with in-RAM `advance_to`/`snapshot` checkpointing and $O(|\text{dirty pages}|)$ rollback across `eval` / `eval_batch` differential probes (`xor_delta`, `RegAtPc`/`MemAtPc`), plus concrete LLVM slice evaluation reusing `ir_semantics` to detect symbolic-branch drift.

#### IR Forensics & Project Discovery
- **`karyo_ir_analysis` (`ir_diagnostics.hpp`, `const llvm::Module&`):**
  - `diagnose_indirect_sites` (`ir_diag_sites.cpp`): `blocked_by_unknown_write`, `blocked_by_mutable_memory`, `dispatch_key_widened`, `finite_domain_overflow`, `blocked_by_call_return`, `symbolic_arg_dependent`.
  - `inspect_global_memory` (`ir_diag_memory.cpp`): VA-span clusters (`readonly_table`, `atomic_lock`, `arena_candidate`, `shared_global`).
  - `diagnose_residual_loads` (`ir_diag_loads.cpp`): `phi_ptr`, `aliased_by_unknown_write`, `non_const_overlay`, `cone_too_wide`, `arg_or_global_deref`, `synth_or_table_unfolded`.
- **Project:** `pdata_callees_in_range`, `external_ranges_from_pdata`, and `call_graph` (bounded static graph with leaf-first `bottom_up_order`).

### 4.5 LLVM IR → Bitwuzla SMT Engine
- **Read-only (`src/smt/`):** `SmtEngine` accepts only `const llvm::Module&`; finds entries via `karyo.entry_func` and reuses `ir_semantics`, `finite_domain`, `iat_binding`.
- **Evaluator & CoI Slicer:** `smt_ir_eval.{hpp,cpp}` lowers scalar/integer ops (incl. `nsw`/`nuw`/`disjoint`/`exact`/`nneg` UB predicates, `FreezeInst`, overflow `ExtractValueInst`, scalar intrinsics). `ConeOfInfluenceBuilder` (`cone_slice.cpp`) slices backwards with dominating edge guards, speculative `guard_ub` rollback, isolated `FreezeInst` absorption, bounded ($\le 16$-block, $\le 8$-in) acyclic merge-PHI `ite`s, inductive PHI sets, and guarded `Constant`-overlay loads.
- **Translator (`translator.cpp`):** Little-endian `Array(BV64, BV8)` for `addrspace(1)`, per-translation `frame_mem` for non-escaping static allocas, incremental per-output queries, shared wall-clock `deadline` (`timed_out`/`complete`/`EquivStatus::Unknown`), `undef_tainted` cleared only by `FreezeInst`, constrained `ret_addr_ptr`, fail-closed on reachable `unreachable` / non-`nounwind` / unknown struct intrinsics.
- **Primitives:** `verify_equiv`, `find_opaque_predicates`, `find_branch_comparisons` (all CoI-sliced with guarded concrete pre-filtering), 3-tier `enumerate_indirect_sites` (`finite_domain` → CoI → bounded `SmtTranslator`), and relocated-PE `verify_by_emulation` (`EmulationInputCase`/`InputCase`, return regs incl. x86 `EDX`/`XMM0`, marshaled buffers/globals, callee-saved canaries, `RSP`/`ESP`, DF, synthetic PE for `from_raw_code`).

### 4.6 COFF Emission & PE Binary Patching
- **COFF Codegen (`coff_codegen.cpp`):** Relocatable `.obj` with `__chkstk`/`_chkstk`, symbolizing `addrspace(1)` constants across `inttoptr`/`GEP`/arith/`select`/atomics/`MemIntrinsic`s to `__karyo_va_<hex>` / `__karyo_iat_<name>` globals for true COFF relocations.
- **Preview & Trace-Slice Firewall:** `emit_coff_object(allow_preview=false)` (enforced by `patch_binary` and `verify_by_emulation`) refuses `!karyo.preview_stubbed`, `!karyo.trace_slice` (both propagated across `link`, `from_ir_like`, and `extract_region`), and forbidden intrinsics (`jump_indirect`, `unexplored`, `clobber_reg.*`, `entry_reg`, `sys_insn`, `userop.*`). Opt-in `allow_preview=true` clones, runs `strip_site_bundles` + `stub_open_sites_for_preview(zero_clobber_regs=true)`, verifies, and emits preview COFF.
- **Shims & Stubs (`pe_runtime_stubs.cpp`):** Zydis ABI adapters (`.pdata`/`UNWIND_INFO` on x64, `ret N` on x86), `__chkstk`/`memcpy`/`memmove`/`memset`/`call_indirect`/`fastfail` stubs, and `karyo.raw_state_abi` alignment with `use_raw_state_shim`.
- **Mini-Linker & Detours (`pe_patcher.cpp`):** Injects `.karyo` section or fills `wipe_ranges` (dead VM/dispatcher bodies minus detour/patch/import slots), prioritizes `global_syms` over `__karyo_va_<hex>`, resolves `REL32`/`ADDR64`/`DIR32`, preserves `FF 15` `import_rewrites` via Zydis, emits `.reloc` only for in-image targets, and patches entry detours.

---

## 5. Experimental Session Model (Git-for-Deobfuscation)

```text
target.karyo/
├── state.sqlite   # Metadata, functions, CFGs, experiment DAG, metrics, audit log
└── objects/       # Content-addressed zstd blobs (LLVM .bc, overlays, .obj)
```
- **Workspace paths:** The Python and C++ APIs pass the workspace directory as UTF-8. `state.sqlite` and `objects/` must resolve under the same native directory, including on Windows. Opening a missing workspace must not create a database.
- **Operations:** `checkpoint`, `experiment()`, `commit`, `rollback`, `branch`, `checkout`, `diff`.
- **Metrics per commit:** `blocks`, `ir_insns`, `unresolved_indirect_jmps`, `mba_score`, `cyclomatic_complexity`, `equiv_status`.

---

## 6. Agent-First Interface (OOP Python API + `SKILL.md`)

No MCP, no CLI—agents use `import karyo` (`python/karyo/`):
- **`project.py` (`Project`):** `create(..., discover_functions=...)`, `imports` (`stub_va`), `iat_callee_effects`, `pdata_callees_in_range`, `external_ranges_from_pdata`, `call_graph`, `func_containing`, `emulate(..., input_case=..., protect_ranges=..., cpuid=..., fast_forward=..., break_on_pc_hits=...)`, `capture_trace_snapshot`, `trace_observe`, `lift_trace`, `concrete_oracle`.
- **`trace.py`:** `TraceSnapshot` (`find_value`), `InjectSpec` (`.reg`/`.mem`, `at_step`/`at_pc`/`xor_delta`), `CaptureSpec` (`.reg`/`.mem`/`.reg_at_pc`/`.mem_at_pc`), `TraceStopSpec`, `TraceObservationReport`, `TraceLiftResult` (`eval_concrete`, `verify_against_oracle`), `ConcreteForkOracle` (`advance_to`, `snapshot`, `eval`, `eval_batch`), `BreakpointHitSpec`.
- **`function.py` (`Function`):** Lifting, isolated `replace_ir`, `compile_coff(out_path=None, *, allow_preview=False)`, `emulate`, `verify_by_emulation` (`VectorDiffResult`).
- **`ir.py` (`LiftedIR`):**
  - Composition & queries: `clone()`, `link(..., internalize=, always_inline=)` (rollback-safe, metadata/taint-preserving), `image_bounds`, `external_call_targets`, metadata-only `inspect_blocks()`, forensic helpers, cached `ir.graph()` (`IRGraph`), `dominates`, `eval_boolean_cone`.
  - Transforms: `apply_pass`, atomic `with ir.edit() as tx:` (`IRTransaction`), single-op verbs (`prune_covered_switches`, `canonicalize_constant_calls`, `compact_stack_frame`, `strip_dead_timing`, `strip_site_bundles`, `stub_open_sites_for_preview`, `split_overlapping_allocas`, `promote_memory_arena`), `extract_region`, `prove_loop_invariants`, `emit_coff`. Removed: `replace_call_with_iat`, `fold_icmps`, `promote_vm_context`.
- **`experiment.py` / `overlay.py` / `passes.py` / `smt.py`:** `Experiment` DAG, `OverlayMap`, `PassSpec.with_params(...)`, and read-only Bitwuzla bindings.
- **`types.py`:** `IRInstruction`, `IRValue` (>64-bit consts), `ConcolicSession`, `ConcolicResult` (`walk_profile`, `dirty_blocks`, `diagnose_sites`), `ConcolicConfig` (7 sub-specs), `UnknownApiDiagnostic`, `Win32ApiSig`/`lookup_win32_api`, `PassPluginInfo`/`load_pass_plugin`/`loaded_pass_plugins`, forensic dataclasses, `JumpIndirectSiteInfo`.
- **`skills/karyo/SKILL.md`:** Agent playbook synced with the public API via the commit guard.
