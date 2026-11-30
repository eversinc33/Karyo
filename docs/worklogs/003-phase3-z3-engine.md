# Worklog 003 — Phase 3 LLVM IR $\rightarrow$ Z3 Lifter, Equivalence Verifier & Interleaved CFG Recovery

**Date:** 2026-11-26  
**Status:** Complete  
**Spec Reference:** [doc/spec/SPEC.md](../spec/SPEC.md)

---

## 1. What Was Built

1. **LLVM IR $\rightarrow$ Z3 Symbolic Engine (`include/karyo/z3_engine.hpp`, `src/z3_engine.cpp`):**
   - Linked system `z3` (`4.13.3.0`) into `karyo_core`.
   - Implemented **single-source-of-truth** translation from LLVM 19 IR directly into Z3 bitvectors (`BV(1)..BV(128+)`) and byte-addressed `Array(BV_ptr, BV8)` memory:
     - Reverse-Post-Order (RPO) state-merging via `z3::ite` on DAGs (preventing $2^N$ path explosion across sequential diamond chains) + bounded loop unrolling (`max_loop_iters`) for loops.
     - Supports full integer/bitwise arithmetic, shift-overflow semantics, casts, `ICmp` (all 10 predicates), `Select`, `PHI`, `Alloca`/GEP/local memory, overflow intrinsics (`uadd`/`sadd`/`usub`/`ssub`/`umul`/`smul.with.overflow`), bitops (`ctpop`, `ctlz`, `bswap`), `raw_state_abi` register array outputs, and models external calls / opaque intrinsics as Z3 **uninterpreted functions (`UF`)**.
   - **Fast `QF_BV` Constant-Table MUX Optimization:** Detects `addrspace(1)` symbolic loads rooted at a `Constant` `OverlayMap` base VA (handling `add`, `or disjoint` from LLVM `InstCombine`, and `GEP`) and emits a word-level `z3::ite` lookup before falling back to `Array` theory—reducing jump-table Z3 enumeration from $>3\text{ s}$ down to **`~70 ms`**.

2. **Fuzz-Then-Prove `verify_equiv` (`Z3Engine::verify_equiv`, `karyo.z3.verify_equiv`, `exp.verify_equiv`):**
   - **Stage 1 (Concrete `llvm::APInt` Fuzzer):** Evaluates candidate modules across curated boundary values (`0, 1, -1, INT_MIN, INT_MAX, alternating bits`) + PRNG inputs, rejecting broken hypotheses in microseconds.
   - **Stage 2 (Z3 Bit-Exact Proof):** Proves mathematical equivalence across all $2^{256}$ inputs (`z3_proven`), or extracts exact concrete 64-bit counterexamples (`counterexample_found`) for subtle corner cases (e.g., 1-in-$2^{64}$ magic constants that random fuzzing cannot hit).

3. **Z3-Backed Deobfuscation Passes & Interleaved CFG Loop:**
   - **`OpaquePredicatePass` (`z3_opaque_pred` / `passes.Z3OpaquePred`):** Queries Z3 under exact block reachability constraints (`reach && !cond` / `reach && cond`) to fold number-theoretic and algebraic opaque predicates (e.g., `((x * (x + 1)) & 1) != 0`) into unconditional branches.
   - **`IndirectBranchResolvePass` (`z3_indirect_br` / `passes.Z3IndirectBr`) & `Project::resolve_indirect_jumps`:** Iteratively lifts partial CFGs, enumerates feasible `@karyo.jump_indirect` targets via Z3 + `OverlayMap`, feeds resolved edges back into `Disassembler::build_cfg`, and re-lifts `CPUI_BRANCHIND` directly into native LLVM `SwitchInst`s (which compile cleanly to COFF `.obj` and patch back into runnable PE executables).

4. **Python OOP API, CLI & Agent Skill:**
   - Added `python/karyo/z3.py` (`karyo.z3.verify_equiv`, `EquivProof`), `exp.verify_equiv(fn)`, `fn.resolve_indirect_jumps()`, `passes.{Z3OpaquePred,Z3IndirectBr,DEOBF_Z3_PIPELINE}`, and CLI commands `verify-equiv` and `resolve-cfg`.
   - Synced [skills/karyo/SKILL.md](../../skills/karyo/SKILL.md).

---

## 2. Key Technical Notes for Future Agents
- **LLVM `InstCombine` `or disjoint` on Table Indexing:** For aligned base addresses like `0x140002000`, LLVM `InstCombine` rewrites `0x140002000 + ((rcx & 3) << 3)` into `or disjoint i64 %shifted, 0x140002000`. `find_const_table_base()` inspects both `Add` and `Or` binary operators so constant jump tables and S-boxes always hit the fast `QF_BV` MUX path.
- **Representing `i1` as `BV(1)` in Z3:** Keeping LLVM `i1` values as 1-bit bitvectors (`bv_sort(1)`) inside `Z3Translator`'s value environment—converting to Z3 `bool` only at branch conditions and `ite` guards—avoids Bool-vs-BitVec sort mismatches on `zext i1`, `xor i1`, and `and i1`.

---

## 3. Verification
- `cmake --build build -j$(nproc)` — **0 errors, 0 warnings**
- `ctest --test-dir build --output-on-failure` — **15/15 C++ tests passed (`0.76s`)**
- `PYTHONPATH=build/python:python pytest tests/python -vv` — **6/6 Python E2E tests passed**, including:
  - Experiment Z3 proof gate (`exp.verify_equiv(fn)` $\rightarrow$ `z3_proven`), CLI `verify-equiv`, PE patching, and Unicorn execution on combined number-theoretic opaque predicate + MBA code.
  - Full interleaved indirect jump-table recovery (`1` block $\rightarrow$ `5` blocks + LLVM `SwitchInst` $\rightarrow$ COFF compile $\rightarrow$ PE detour patch $\rightarrow$ Unicorn differential execution across 6 inputs).

---

## 4. Next Steps (Phase 4)
1. **Native Unicorn Micro-Emulation in C++ (`include/karyo/emulator.hpp`, `src/emulator.cpp`):**
   - Link `libunicorn` into `karyo_core` (`fn.emulate(regs=..., max_insns=...)` returning final registers, execution trace, and memory snapshot slices for `OverlayMap`).
2. **VM Devirtualization Primitives:**
   - Implement `VMContextPromotionPass` (promoting virtual register/VIP/VSP context struct fields in `addrspace(1)` to SSA `alloca`s) and `TraceDevirtHelper` (trace-guided VM handler lifting + constant bytecode overlay folding).
   - Add differential Unicorn execution helper right inside Karyo (`proj.differential_test(...)`).
