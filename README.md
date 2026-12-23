<p align="center">
  <img src="docs/logo.png" alt="KARYO Logo" style="width: 300px">
  <h1 align="center">Karyo</h1>
  <p align="center"><a href="README.zh-Hans-CN.md">简体中文</a></p>
  <p align="center">Agent-first binary lifter and bin2bin devirtualization/deobfuscation framework.</p>
</p>

<p align="center">
  <a href="https://github.com/eversinc33/Karyo/actions"><img src="https://github.com/eversinc33/Karyo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/version-0.2.0-blue" alt="Version">
  <a href="https://github.com/eversinc33/Karyo/blob/main/LICENSE"><img src="https://img.shields.io/github/license/eversinc33/Karyo?style=flat&colorA=222222&colorB=58A6FF" alt="License"></a>
  <img src="https://img.shields.io/badge/core-c++-blue" alt="C++">
  <img src="https://img.shields.io/badge/API-python-blue" alt="Python">
</p>

**Karyo** is an **Agent-First** devirtualization, deobfuscation and binary lifting framework, integrating LLVM, SLEIGH, Bitwuzla, CoBRA and Unicorn, targeting Windows x86 (32 and 64bit) PEs. Lifting puts you back on the same level that compile-time obfuscators are working on, and Karyo is designed to make this as friction-less as possible.

### Features & Architecture

Karyo models deobfuscation as a programmable, iterative pipeline (**x86/x64 -> SLEIGH P-Code -> Direct-SSA LLVM 19 IR -> Windows COFF -> Patched PE**). Rather than a one-click out-of-the-box unpacker or devirtualizer, it exposes composable C++/Python primitives for writing target-specific exploration hooks, structured IR edits, custom pass pipelines, overlays, and binary patches:

- **Agent-First Python API (`nanobind`):** Write concise, typed Python scripts directly against the in-process C++20 core (`import karyo`), paired with a ready-to-use agent playbook in [`skills/karyo/SKILL.md`](skills/karyo/SKILL.md).
- **Transactional Workspace (`state.sqlite` + content-addressed blobs):** Every transformation runs inside an explicit `experiment()` branch with automatic IR metrics diffs, snapshots, `commit`, and `rollback`—built for iterative, trial-and-verify agent workflows.
- **Pure-P-Code Concolic Explorer & Direct-SSA Lifter:** Explores obfuscated functions and custom/commercial VMs (VMP, TVM, AuraStealer, etc.) purely at the SLEIGH P-Code level using a hash-consed expression DAG (`ValueGraph`), copy-on-write byte-granular state (`EvalState`), finite-domain/`KnownBits` reasoning (`ValueFacts`), and staged topological diamond/loop joins—then emits clean SSA LLVM IR in a single pass with zero register-alloca bloat. Supports configurable `NodeKey`/VPC tracking, programmable call boundaries, batch exploration (`explore_concolic_batch`), and incremental `ConcolicSession.resume()` for interactive indirect-jump resolution.
- **Structured IR Graph & Atomic Editing:** Inspect lifted LLVM IR via cached SSA/CFG/dominator/SCC views (`ir.graph()`), evaluate boolean cones (`ir.eval_boolean_cone`), and apply multi-op IR rewrites inside verified, rollback-safe `with ir.edit() as tx:` transactions—no brittle IR text parsing or regex patching.
- **Composable Deobfuscation Pass Library (27 LLVM NewPM Passes), Native LLVM Pass Plugins & CoBRA MBA:** Mix standard LLVM 19 passes, user-compiled native C++ LLVM 19 pass plugins (`karyo.load_pass_plugin("my_pass.so")`), native IR region slicing (`ir.extract_region`), and Karyo's native deobfuscation passes—including radix-agnostic LUT synthesis & multi-digit fusion (`fold_luts`), greatest-fixpoint Hoare loop-invariant proving (`prove_loop_invariants`), `SF xor OF` signed-compare recovery (`flag_compare_fold`), overlay constant/select folding (`overlay_fold`), correlated branch & finite-set propagation (`branch_cond_prop`, `finite_set_prop`), CFF dispatcher specialization (`path_specialize`), algebraic MBA simplification (`mba_simplify`), Bitwuzla-backed opaque-predicate / branch-comparison / indirect-jump recovery (`smt_opaque_pred`, `smt_branch_cmp`, `smt_indirect_br`), and Trail of Bits' **CoBRA** MBA engine (`cobra_mba`).
- **Layered `OverlayMap` & Fast-Path Unicorn Micro-Emulation:** Layer runtime snapshots (decrypted bytecode, unpacked `.data`, resolved handler tables) with explicit `Constant`/`Mutable`/`Volatile` memory policies on top of the PE image, driven by fast-path Unicorn breakpoints, watchpoints, TEB/PEB setup, and wildcard pattern scanning (`find_pattern`).
- **Formal (`Bitwuzla`) & Differential (`Unicorn`) Verification:** Read-only Bitwuzla SMT engine with loop-immune Cone-of-Influence slicing and per-output equivalence proofs (`smt.verify_equiv`), complemented by side-by-side relocated-PE Unicorn differential testing (`verify_by_emulation`) with auto-marshaled `InputCase` buffers and ABI checks.
- **ASLR-Safe bin2bin COFF Codegen & PE Patching:** Compiles simplified LLVM IR directly to Windows COFF (`.obj`) with native relocations, Win64/x86 ABI shims, non-destructive IAT extension (`add_imports` / `import_rewrites`), `.pdata`/`.reloc` updates, and in-place (`wipe_ranges`) or `.karyo`-section detour patching.

### Getting started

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

* Devirtualizer for a VMProtect 3.0.9 (x86) crackme ([`examples/vm-vmp3.0.9/devirtualize.py`](examples/vm-vmp3.0.9/devirtualize.py))
* Devirtualizer for VMProtect 3.9.4 (x64) single VM ([`examples/vm-vmp3.9.4/devirtualize.py`](examples/vm-vmp3.9.4/devirtualize.py))
* Devirtualizer for the AuraStealer VM 1.8.1 (x64) ([`examples/vm-aurastealer/devirtualize.py`](examples/vm-aurastealer/devirtualize.py))
* Devirtualizer & dynamic API resolver for Tencent VM (`.tvm0`, x64) binaries & kernel drivers ([`examples/vm-tvm/devirtualize.py`](examples/vm-tvm/devirtualize.py), [`examples/vm-tvm/resolve_apis.py`](examples/vm-tvm/resolve_apis.py))
* XOR string-table decoder & optimizer ([`examples/structured-ir-xor-fold/solve.py`](examples/structured-ir-xor-fold/solve.py))

Devirtualized Tencent VM DriverEntry for ACE:

![](./docs/tvm.jpeg)

### Disclaimer

**Karyo** is experimental software, and as any software, not free of bugs. Feel free to [report bugs and request features via GitHub Issues](https://github.com/eversinc33/Karyo/issues). Please include a minimal reproducer (or the sample) and the relevant logs.

### License and Attribution

All original material in this repository is licensed under the [MIT License](LICENSE), except for the vendored third-party modules under `third_party/`, which retain their respective licenses:

- [`third_party/sleigh/`](third_party/sleigh/) (Ghidra SLEIGH) — **Apache License 2.0** ([`LICENSE`](third_party/sleigh/LICENSE))
- [`third_party/cobra/`](third_party/cobra/) (Trail of Bits CoBRA) — **Apache License 2.0** ([`LICENSE`](third_party/cobra/LICENSE))

External system dependencies linked at build time include LLVM 19 (Apache-2.0 with LLVM Exception), LIEF (Apache-2.0), Zydis (MIT), Bitwuzla (MIT), SQLite3 (Public Domain), zstd (BSD-3-Clause), nanobind (BSD-3-Clause), and Unicorn Engine (**GPL-2.0-only**). Karyo is distributed as source code only (build locally via `Dockerfile` or CMake) rather than pre-built binaries or images.
