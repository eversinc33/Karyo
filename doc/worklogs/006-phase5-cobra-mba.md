# 006 — Phase 5: Trail of Bits CoBRA MBA Integration & Verification

**Date:** 2026-11-27  
**Status:** Complete & Verified (`18/18` C++ tests, `12/12` Python E2E tests, verified live on Remus Stealer `0x140008EA0`)

---

## 1. What Was Built

1. **Zero-Network-Fetch Vendored `third_party/cobra/` (`Apache-2.0`):**
   - Vendored Trail of Bits' **CoBRA** (`lib/core`, `lib/llvm`, `lib/verify`, `parser/ExprParser`) as static library `karyo_cobra` (`C++23`) linked directly into `karyo_core` with lightweight, zero-dependency `absl::flat_hash_map` and 4-lane portable `hwy` SIMD shims (`third_party/cobra/shims/`).
2. **Upgraded LLVM IR MBA Detector (`third_party/cobra/lib/llvm/MBADetector.cpp`, `IRReconstructor.cpp`, `CobraPass.cpp`):**
   - Removed the legacy `HasPolynomialMul` skip so CoBRA's full 36-pass orchestrator (including `MixedProductRewriter`, `SemilinearPasses`, `DecompositionEngine`, and `MultivarPolyRecovery`) runs on LLVM IR.
   - Added C-integer-promotion `TruncInst` (`i64/i32 -> i16/i8`) root & inner traversal (disabling `LShr` below narrowing `trunc` boundaries since `+, -, *, &, |, ^, <<` commute with reduction $\bmod 2^M$) and `CreateZExtOrTrunc` leaf reconstruction.
   - Fixed loop-header induction `PHINode` classification (`phi [0, %entry], [%next, %loop]`) so loop counters are treated as leaf variables rather than cyclic diamond PHIs.
3. **Multi-Tier Equivalence Verification Gate (`include/karyo/cobra_mba.hpp`, `src/cobra_mba.cpp`, `Z3Verifier.cpp`):**
   - Switched `Z3Verifier` to explicit `"QF_BV"` bit-blasting (`Z3_mk_solver_for_logic`).
   - Every candidate simplified by CoBRA passes through:
     1. CoBRA's internal spot-check + `FullWidthCheck`.
     2. **Z3 `QF_BV` formal equivalence proof** (`Z3VerifyExprs`), immediately rejecting any counterexample.
     3. **Exhaustive $2^{N \cdot W}$ state-space proof** when $N \cdot W \le 20$ (proving e.g. 8-bit 2-variable `((x|y)*(x&y)) + (((x&y)^y)*(x&~y)) == x * y` across all $65,536$ inputs in `<5 ms` where Wallace-tree multiplier SAT bit-blasting times out), or a **256-vector corner + random full-width check** on 64-bit anti-SMT non-linear multipliers.
4. **Full C++, Python OOP, Pass Pipeline & CLI Exposure:**
   - **C++:** `karyo::CoBRAEngine::simplify_expression(...)`, `karyo::CoBRAEngine::simplify_module(...)`, `LiftedModule::simplify_mba_cobra(...)`, `"cobra_mba"` pipeline token, and `karyo-cli cobra-expr`.
   - **Python OOP:** `karyo.cobra_simplify(expr, bitwidth=64, verify_z3=True)` returning `CoBRAResult`, `ir.cobra_simplify(...)`, `passes.CoBRAMBA` (integrated into `DEOBF_Z3_PIPELINE` and `DEOBF_VM_PIPELINE`).
   - **JSON CLI Tool Call:** `python3 -m karyo cobra-simplify --expr "..." --bitwidth 16` and `python3 -m karyo cobra-simplify --workspace sample.karyo --va 0x...` (with transactional `verify_equiv` commit/rollback gate).

---

## 2. Verification Results

```bash
cmake --build build -j16
ctest --test-dir build --output-on-failure
PYTHONPATH=build/python:python:tests/python pytest tests/python -vv
```

- **C++ Unit Tests:** `18/18` passed (`Phase5CoBRAMBATest` covering linear, semilinear, Remus 16-bit mixed-product, 2-variable multiplier identity, 14-term 64-bit quadratic MBA, and lifted x64 native code proven equivalent via `Z3Engine::verify_equiv`).
- **Python E2E Tests:** `12/12` passed (`test_phase5_cobra_mba_e2e.py` verifying standalone API, CLI `--expr` and `--workspace/--va` tool calls, and end-to-end UTF-16LE wide-string decryption loop verified via `exp.verify_by_emulation`).
- **Live Malware Check (Remus Stealer `0x140008EA0`):** `fn.resolve_indirect_jumps(overlay=ov, opt_pipeline=passes.DEOBF_Z3_PIPELINE)` automatically eliminated `0xA36F` (`41839`) and collapsed the 19-instruction mixed-product string decryptor MBA down to `(23696 * idx + 23696) ^ wchar`, while also simplifying the function's obfuscated `UNICODE_STRING` length calculations.

---

## 3. Deferred Future Items

Per project scope alignment, Windows PE32/PE32+ deobfuscation, CoBRA MBA solving, VM devirtualization, Z3 verification, and relocated-PE emulation verification are complete; optional IDA `idalib` bridge and Linux ELF support remain deferred.
