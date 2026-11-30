# Worklog 001 — Phase 1 Foundation & Core Pipeline

**Date:** 2026-11-26  
**Status:** Complete  
**Spec Reference:** [doc/spec/SPEC.md](../spec/SPEC.md)

---

## 1. Architectural Decisions
- **Scope:** Standalone headless, agent-first RE/deobfuscation framework targeting **Windows PE32 / PE32+ (x86 & x86-64)** first. Linux ELF and IDA (`idalib`) bridge deferred to Phase 5.
- **Core Stack (verified installed locally):**
  - C++20 (`g++ 14.2.0`), CMake `3.31.6`, Ninja
  - **LLVM 19.1.7** (`/usr/lib/llvm-19/lib/cmake/llvm`, `-lLLVM-19`, includes full `X86` target)
  - **LIEF 0.17.0** (`find_package(LIEF)`)
  - **Zydis 4.1.1** (`find_package(zydis)` / `Zydis::Zydis`) — chosen over `iced-x86` because `iced-x86` lacks official C/C++ bindings
  - **SQLite3** + **libzstd** — transactional experiment DAG + content-addressed blob store
  - **Z3 4.13** (`/usr/include/z3++.h`) — Phase 3 LLVM IR $\rightarrow$ Z3 lifter & equivalence verifier
  - **Unicorn 2.1.1** — Phase 4 micro-emulation & trace-guided VM devirtualization
  - **GTest** + **Python 3.13 / pytest**
- **Interface:** No MCP. Local SQLite workspace (`target.karyo/`) + in-process OOP Python API + CLI + [skills/karyo/SKILL.md](../../skills/karyo/SKILL.md).

---

## 2. What Was Built
1. **Vendored Minimal Ghidra SLEIGH (`third_party/sleigh/`):**
   - 25 minimal Apache-2.0 `libsla` C++ files + compiled `x86.sla` and `x86-64.sla` specs.
   - Zero Java/network dependencies; builds cleanly into `libkaryo_sleigh.a` with `-lz`.
2. **PE Image & Layered Overlay Maps (`include/karyo/{pe_image,overlay}.hpp`, `src/{pe_image,overlay}.cpp`):**
   - LIEF 0.17 loader for Windows PE32 / PE32+ (`.text`, `.rdata`, `.data`, IAT imports, exports, Win64 `.pdata` `RuntimeFunctionX64` entries).
   - `OverlayMap` with byte-level layering (`Constant`, `Mutable`, `Volatile`), `mark_const_range`, `read_const_uint`, and binary serialization for workspace persistence.
3. **Zydis Disassembler, Interleaved CFG & Triage (`include/karyo/disasm.hpp`, `src/disasm.cpp`):**
   - Fast x86/x86-64 decoding, recursive CFG construction with explicit `unresolved_indirect_blocks` and `extra_edges` feedback hook, function discovery (`entry`, `export`, `.pdata`, call targets), obfuscation triage scoring, and `JMP rel32` detour encoder.
4. **SLEIGH P-Code $\rightarrow$ Clean LLVM 19 Lifter (`include/karyo/{sleigh_engine,llvm_lifter}.hpp`, `src/{sleigh_engine,llvm_lifter}.cpp`):**
   - Pre-LLVM backward dead-flag elimination (`CF, PF, AF, ZF, SF, OF`) + dead unique-temp pruning.
   - Clean register model: canonical architectural registers as entry-block `addrspace(0)` `alloca`s (promoted immediately to pure SSA by `mem2reg`) with sub-register bit-slicing; target PE RAM isolated in `addrspace(1)`.
   - Handles intra-instruction relative P-Code branches (`CMOVcc`, `REP`, etc.).
   - **Built-in Karyo LLVM Pass Helpers:**
     - `overlay_fold` (`OverlayConstantFold`): folds constant `addrspace(1)` loads backed by `OverlayMap` into `ConstantInt`s.
     - `mba_simplify` (`MBASimplify`): associative add-tree + sub-tree algebraic pattern matcher collapsing linear MBA identities (e.g., `(x^y) + 2*(x&y) -> x+y`) that defeat stock LLVM `-O2` (and resilient to LLVM `Reassociate`).
   - **Windows COFF `.obj` Codegen:** `LiftedModule::emit_coff_object()` lowers `addrspace(1)` pointers and emits valid `IMAGE_FILE_MACHINE_AMD64` (`0x8664`) and `IMAGE_FILE_MACHINE_I386` (`0x014C`) COFF object files via LLVM 19 `TargetMachine`.
5. **Transactional Experiment Workspace (`include/karyo/workspace.hpp`, `src/workspace.cpp`):**
   - `target.karyo/` directory backed by SQLite3 (WAL mode) + zstd-compressed SHA-256 content-addressed blob store (`objects/`).
   - Full Git-style experiment DAG: `begin_experiment`, `commit_experiment`, `rollback_experiment`, `checkout`, `diff_function`, `history`, `branches`.
6. **Agent-First Interface (No MCP):**
   - Native CPython 3.13 C++20 extension (`src/python_module.cpp` $\rightarrow$ `_karyo_native.so`).
   - OOP Python package (`python/karyo/`): `Project`, `Function`, `CFG`, `OverlayMap`, `LiftedIR`, `Experiment` context manager (auto-rollback on uncommitted exit), `passes` descriptors, and JSON CLI (`python -m karyo` + native `karyo-cli`).
   - Agent playbook at [skills/karyo/SKILL.md](../../skills/karyo/SKILL.md).

---

## 3. Key Technical Notes for Future Agents
- **LLVM `-O2` vs. Linear MBA:** Stock LLVM 19 `-O2` does *not* simplify `(x ^ y) + ((x & y) << 1) -> x + y`, and its `Reassociate` pass can reorder `((x ^ y) + 2*(x & y)) + C` into `((x ^ y) + C) + 2*(x & y)`. `LiftedModule::simplify_mba()` flattens associative `add` chains so MBA reduction works regardless of pass order.
- **Address Space Legalization for COFF:** Lifted IR uses `addrspace(1)` for target PE memory so alias analysis separates target RAM from local register/stack allocas (`addrspace(0)`). `emit_coff_object()` clones the module and rewrites `addrspace(1)` loads/stores to `addrspace(0)` before X86 TargetMachine emission so the live lifted module stays untouched.
- **Python Extension Note:** Built directly against CPython 3.13 C-API (`<Python.h>`) with `PyCapsule`-wrapped `std::shared_ptr` handles.

---

## 4. Verification
- `cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build -j$(nproc)` — **0 errors, 0 warnings**
- `ctest --test-dir build --output-on-failure` — **8/8 C++ tests passed (0.26s)**
- `PYTHONPATH=build/python:python pytest tests/python -vv` — **2/2 Python E2E + CLI tests passed (0.35s)**

---

## 5. Next Steps (Phase 2 & Phase 3)
1. **Phase 2 — PE Mini-Linker, Detour Patcher & More Pass Helpers:**
   - Implement `PEPatcher` (LIEF section injection `.karyo`, COFF relocation resolver for `__karyo_va_*` / `__karyo_iat_*`, `.reloc` base relocations for ASLR, Zydis detour trampoline + ABI shim).
   - Add `StackPromotionPass` (RSP / custom VM-SP constant-offset promotion to `addrspace(0)` `alloca`s) and `CFFUnflattenPass` (dispatcher specialization).
2. **Phase 3 — LLVM IR $\rightarrow$ Z3 Lifter & Equivalence Verifier:**
   - Link system `libz3` (`/usr/include/z3++.h`) into `karyo_core`.
   - Implement `Z3Lifter` (LLVM IR $\rightarrow$ `z3::expr` BitVec + `Array(BV64, BV8)` memory seeded by `OverlayMap`), `verify_equiv` (fuzz-then-prove with concrete counterexamples), `OpaquePredicatePass`, and `IndirectBranchResolvePass`.
3. **Phase 4 — Unicorn Micro-Emulation & VM Devirtualization:**
   - Wire Unicorn (`libunicorn`) for concrete traces, memory snapshots $\rightarrow$ `OverlayMap`, `VMContextPromotionPass`, and differential testing of patched vs. original functions.
