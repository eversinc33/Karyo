<p align="center">
  <img src="docs/logo.png" alt="KARYO Logo" style="width: 300px">
  <h1 align="center">Karyo</h1>
  <p align="center"><a href="README.zh-Hans-CN.md">简体中文</a></p>
  <p align="center">Agent-first binary lifter and bin2bin devirtualization/deobfuscation framework.</p>
</p>

<p align="center">
  <a href="https://github.com/eversinc33/Karyo/actions"><img src="https://github.com/eversinc33/Karyo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/version-0.2.2-blue" alt="Version">
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="Version">
  <img src="https://img.shields.io/badge/core-c++-blue" alt="C++">
  <img src="https://img.shields.io/badge/API-python-blue" alt="Python">
</p>

**Karyo** is an **Agent-First** devirtualization, deobfuscation and binary lifting framework, integrating LLVM, SLEIGH, Bitwuzla, CoBRA and Unicorn, targeting Windows x86 (32 and 64bit) PEs. Lifting puts you back on the same level that compile-time obfuscators are working on and Karyo is designed to make this as friction-less as possible.

### Optional Android static reader (this branch)

Use [karyo_android](docs/android.md) for read-only APK, DEX and Android ELF indexing, bounded disassembly and IL2CPP metadata header checks. Install with `python -m pip install ".[android]"`, then run `python -m karyo_android app.apk` for the default JSON report.

For ARM LLVM output, install `python -m pip install ".[arm-llvm]"` and run `python -m karyo_android libdemo.so --symbol sum_two --llvm > sum.ll`. For an APK, replace `libdemo.so` with `app.apk --member lib/arm64-v8a/libdemo.so`. The verified IR models only the integer return value over bounded paths (acyclic by default). It defaults to two inputs (R0/R1 as `i32` or X0/X1 as `i64`), and `--arg-count N` adds R2/R3 or X2..X7, not an inferred C signature. This reader never executes or JIT-compiles code and is separate from the Windows PE backend.

Replace `--llvm` with `--decompile` for fixed-width pseudocode. `unroll=0` still rejects cycles; `--unroll N` (1..64) bounds per-block visits on each trace within fixed-stack limits. Without `path_split`, encountered conditions and indirect targets must be statically determined. `--inline-depth N` (1..8) inlines known local direct ARM32/Thumb/AArch64 calls and proven singleton local indirect calls inside the selected bytes. Writable-global scratch joins retain every byte possibly written on any predecessor, including writes across inlined callees. Unless every incoming path supplies an equal or PHI-mergeable IR byte value, that byte stays unknown and loads fail as `partial prior store`, never fall back to ELF/BSS initial values. Nested joins and single-predecessor copies preserve may-write records; a later store restores readability only when it defines every requested byte, not on partial coverage. Fully defined byte PHIs and unrelocated ELF/BSS reads at distinct never-written addresses remain supported. Register/stack rules and join-free per-trace `_unroll` behavior are unchanged. This adds no public API, per-predecessor initial-value filling, full cross-function ABI/global runtime-state model or general all-path equivalence solving. Indirect address facts can cross reachable basic blocks and union up to 8 values only when defined on every incoming path. `CALL`/`CALLIND` callee edges receive the proven integer constants still present at the call site, merging all incoming edges of the same physical callee into a complete union of at most 8 values only for bindings defined on every incoming path. With explicit `inline_depth=1..8`, local direct `CALL` or complete singleton local `CALLIND` with a distinct listed `IMARK` continuation forwards the current callee integer facts only along matched `RETURN` edges, using a bounded physical-callsite stack. Every context still shares the physical block incoming environment and its complete at-most-8-value joins, including late unknown/backedge revocation of indirect, LOAD and mode proofs. Default depth zero and unknown, multiple, nonlocal or target-equals-continuation calls still clear continuation facts. A modeled callee without a return does not make its continuation reachable. This routes integer facts without restoring old caller values, assuming saved registers or introducing ABI return summaries. Physical/context states and all work share the existing budgets, while Graph/lifter still enforce inline depth, return-link, SP and ISA checks before any output. No new public API, full cross-function ABI or stack arguments are added. `CALLOTHER` clears integer facts by default. Only the exact SLEIGH `setISAMode()` form (no output, exactly one constant userop-ID input named `setISAMode`, no other parameters) preserves them when the same finite-set analysis proves the complete TB value set equals the listing's fixed ISA bit: `{0}` for ARM or `{1}` for Thumb. Graph construction and lifting share the proven P-Code indices, revoking stale proofs at late incoming edges or backedges. Outside the matched-return exception, missing mode context, missing/unknown/mixed/mismatched TB, overlapping writes and unknown userops still invalidate facts and cause non-return paths to fail closed; `call_site` is not a blanket exemption. Returns retain the existing symbolic-link exception. With explicit inlining, the exact mode-effect form in the same real IMARK as a matched RETURN may forward the callee's current integer facts when TB is unavailable or its complete set is {0,1}; this is not recorded as a fixed-ISA proof. The final lifter still verifies the saved call-site link and SP before publishing any result. Known wrong TB, unmatched or mixed-root returns, other instruction/effect shapes and depth zero remain conservative, and unmodeled callee edges cannot borrow an enclosing return context. The scalar subset adds exact `INT_EQUAL`/`INT_NOTEQUAL` only for two known finite operands, never guessing unknown comparisons. This projects integer results, not full mode state or cross-mode/mixed-ISA listings. Only direct-only graphs without `CALLOTHER`, `LOAD` or indirect transfers bypass constant analysis; mode-only graphs still compute proofs under the existing budgets. Masked-index analysis supports `INT_AND` with one unknown integer and one proven finite mask set: retain the complete output-width submask union up to 8 values within the shared work budget. Acyclic indirect jumps retain all proven local alternatives through explicit conditional dispatch. Read-only tables may supply little-endian values only from complete finite address sets (up to 8), with every byte uniquely mapped, file-backed and unrelocated; the IR selects by the actual address, never an invented index bound. Unknown, out-of-listing or over-limit alternatives and multi-target `CALLIND` fail closed. External calls and unmodeled ISA switches remain unsupported. Only `--native` and `emit_android_object()` require a fresh `_karyo_native` build on `PYTHONPATH`; `emit_android_object(llvm_ir)` emits a relocatable AArch64/ARM/Thumb ELF object without linking or execution. See [the tiny_vm example](docs/android.md#示例静态展开自编的-tiny_vm).

No new public API is added. With `unroll>0`, cyclic graphs may contain complete proven sets of at most 8 `BRANCHIND` targets. On every arrival at a dispatch point, first use the shared LLVM-prefix static probe to prove whether the actual SSA target is constant. A constant follows only its matching proven candidate, never a guessed first/last target. A still-symbolic complete finite target requires `path_split=True` (`--path-split`) and splits all candidates into independent paths via `br i1` chains comparing the original actual integer target for equality. Each trace has independent visits and state; matching SSA copies of the target are specialized only on the chosen dispatch edge, never inferring unknown high register bits, and later writes replace the fact. Only the existing cyclic `_unroll` + `path_split` path gains exact conditional-edge facts, reusing indirect-edge specialization. Symbolic `CBRANCH` remains a real `br i1` with two independent child paths. Real comparison edges propagate Boolean truth and equal integer constants only to state entries with exact SSA identity, including real `COPY` copies. This supports Boolean `zext`/`sext`, `i1 xor`/not, and constant equality proved by `eq` taken / `ne` fallthrough edges in either operand order. Only on actual symbolic `CBRANCH` child paths, LLVM `i1` AND=true proves both operands true and OR=false proves both operands false, nesting through those existing wrappers and literal `eq`/`ne` facts. AND=false and OR=true do not determine either operand; this is not arbitrary integer bitwise inversion and leaves `BRANCHIND` unchanged. General n-bit nonzero values are not guessed to be 1, `trunc` views never imply unknown high bits of wider registers, and overwrites replace facts. All traces share the existing 1024 emitted-block (including dispatch-chain blocks), 100000-operation and 500000-work-unit budget shared by LLVM prefix probes, edge-fact derivation and all pending fact processing. Any over-limit or infinite trace or exhausted budget fails the entire invocation with `ValueError`, without partial IR. No SMT path constraints, arbitrary inequality ranges, loop invariants or general infeasible-path proofs are added. These exact facts can support more flag-driven constant addresses inside handlers and eliminate one class of spurious over-limit traces, but other actually infeasible over-limit traces may still conservatively reject the entire invocation. Existing singleton rules, read-only tables, masks and completeness requirements remain unchanged; multi-target `CALLIND` and unmodeled ISA effects remain rejected.

Optional `.[arm-smt]` adds `solve_projection()` / `find_input_for_return()` and `verify_projection(reference_ir, candidate_ir)` for bounded return-value equivalence, counterexamples and path regression inputs. `--native --smt` gates cleanup with a static equivalence proof. Optional `.[arm-emu]` adds `emulate_projection()` and explicit `verify_projection(..., emulate=True)` checks of offline-emitted AArch64/ARM/Thumb projections, with isolated RX code/RW stack and actual return/instruction-budget validation. Default analysis remains static and never executes target samples or JIT.

### Features & Architecture

Karyo models deobfuscation as a programmable, iterative pipeline (**x86/x64 -> SLEIGH P-Code -> Direct-SSA LLVM 19 IR -> Windows COFF -> Patched PE**). Rather than a one-click out-of-the-box unpacker or devirtualizer, it exposes composable C++/Python primitives for writing target-specific exploration hooks, structured IR edits, custom pass pipelines, overlays, and binary patches:

- **Agent-First Python API:** Write concise, typed Python scripts directly against the in-process C++20 core (`import karyo`), paired with a ready-to-use agent playbook in [`skills/karyo/SKILL.md`](skills/karyo/SKILL.md).
- **Transactional Workspace:** Every transformation runs inside an explicit `experiment()` branch with automatic IR metrics diffs, snapshots, `commit`, and `rollback`—built for iterative, trial-and-verify agent workflows.
- **Pure-P-Code Concolic Explorer & Direct-SSA Lifter:** Explores obfuscated functions and VMs purely at the SLEIGH P-Code level using a hash-consed expression DAG (`ValueGraph`), copy-on-write byte-granular state (`EvalState`), finite-domain/`KnownBits` reasoning (`ValueFacts`), and staged topological diamond/loop joins—then emits clean SSA LLVM IR in a single pass with zero register-alloca bloat. Supports configurable `NodeKey`/VPC tracking, programmable call boundaries and incremental `ConcolicSession.resume()` for interactive indirect-jump resolution.
- **Layered `OverlayMap` & Fast-Path Unicorn Micro-Emulation:** Layer runtime snapshots (decrypted bytecode, unpacked `.data`, resolved handler tables) with explicit `Constant`/`Mutable`/`Volatile` memory policies on top of the PE image, driven by fast-path Unicorn breakpoints, watchpoints, TEB/PEB setup, and wildcard pattern scanning (`find_pattern`).
- **Formal (`Bitwuzla`) & Differential (`Unicorn`) Verification:** Read-only Bitwuzla SMT engine with loop-immune Cone-of-Influence slicing and per-output equivalence proofs (`smt.verify_equiv`), complemented by side-by-side relocated-PE Unicorn differential testing (`verify_by_emulation`) with auto-marshaled `InputCase` buffers and ABI checks.
- **ASLR-Safe bin2bin COFF Codegen & PE Patching:** Compiles simplified LLVM IR directly to Windows COFF (`.obj`) with native relocations, Win64/x86 ABI shims, non-destructive IAT extension (`add_imports` / `import_rewrites`), `.pdata`/`.reloc` updates, and in-place (`wipe_ranges`) or `.karyo`-section detour patching. **SEH TODO**

### Getting started

[Windows x64 native build](docs/windows-native.md) (requires preinstalled SDKs).

#### 1. Build the Docker image

Karyo bundles LLVM 19 (including `g++` and `llvm-19-dev` for compiling custom native LLVM pass plugins), LIEF, Zydis, Unicorn, Bitwuzla, SLEIGH, and CoBRA inside a single Docker image so there are no host dependency issues:

```bash
git clone https://github.com/eversinc33/Karyo.git
cd Karyo
docker build -t karyo .
```

#### 2. Install the agent skill

The skill contains the documentation for your agent to use **Karyo** (including how to run the container with a mounted persistent workspace). Copy [`skills/karyo/SKILL.md`](skills/karyo/SKILL.md) into your agent's skills directory.

#### 3. Use it 

Prompt your agent, e.g.:

> Load the `karyo` skill and fold the string encryption in `sample.exe`

or

> Devirtualize the anti-cheat driver `sample.sys`

### Examples

[examples](examples/) contains Karyo-script examples.

Devirtualized Tencent VM DriverEntry for ACE:

![](./docs/tvm.jpeg)

VMP Ultimate 3.12 switch case with globals:

![](./docs/vmp.jpeg)

### Disclaimer

**Karyo** is experimental software, and as any software, not free of bugs. Feel free to [report bugs and request features via GitHub Issues](https://github.com/eversinc33/Karyo/issues). Please include a minimal reproducer (or the sample) and have your agent generate a bug summary.

You still need ~3 braincells and some money for an AI sub for Karyo to work. I will only support malware analysis use cases - anything else (DRM, AC, other protected software) will be ignored.

Also, run Karyo in a VM if you care about security. As a 50k LoC LLM generated project, expect memory corruption bugs which can *theoretically* execute code in the lifter.

### License and Attribution

All original material in this repository is licensed under the [MIT License](LICENSE), except for the vendored third-party modules under `third_party/`, which retain their respective licenses:

- [`third_party/sleigh/`](third_party/sleigh/) (Ghidra SLEIGH) — **Apache License 2.0** ([`LICENSE`](third_party/sleigh/LICENSE))
- [`third_party/cobra/`](third_party/cobra/) (Trail of Bits CoBRA) — **Apache License 2.0** ([`LICENSE`](third_party/cobra/LICENSE))

External system dependencies linked at build time include LLVM 19 (Apache-2.0 with LLVM Exception), LIEF (Apache-2.0), Zydis (MIT), Bitwuzla (MIT), SQLite3 (Public Domain), zstd (BSD-3-Clause), nanobind (BSD-3-Clause), and Unicorn Engine (**GPL-2.0-only**). Karyo is distributed as source code only (build locally via `Dockerfile` or CMake) rather than pre-built binaries or images.
