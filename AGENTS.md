# AGENTS.md — Spec-Driven Development Guide for Future Agents

Welcome to **Karyo**.

## SDD Documentation Layout
Markdown documentation lives under `docs/`:
- [docs/spec/SPEC.md](docs/spec/SPEC.md) — Source of truth for architecture, module boundaries and invariants.
- [docs/CFAE.md](docs/CFAE.md) — Contract-First Adversarial Engineering (CFAE) development methodology (empirical falsification, contract locking, disjoint fan-out, mechanical ratchets, and 5-point adversarial review).

Agent config & usage guides stay in their standard discovery locations:
- [AGENTS.md](AGENTS.md) — Repository rules and invariants.
- [skills/karyo/SKILL.md](skills/karyo/SKILL.md) — Agent-facing usage skill for the Karyo OOP Python API (keep in sync whenever public API changes, enforced by git commit hook).

## Development Workflow Rules
Follow [docs/CFAE.md](docs/CFAE.md) for all non-trivial engineering work:
1. **Check the spec first:** Every new subsystem or public API must align with `docs/spec/SPEC.md`. If design realities force a change, update `docs/spec/SPEC.md` in the same commit.
2. **Small, verified commits:** Keep git history clean with atomic, passing commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`). Never commit failing builds or failing tests.
3. **Verify end-to-end:** Always run C++ tests (`ctest --test-dir build --output-on-failure`), Python static checks (`ruff check python tests/python`, `mypy python/karyo --ignore-missing-imports`, `python3 -m compileall -q python tests/python`), and Python tests (`PYTHONPATH=build/python:python pytest tests/python -v`) before committing.
4. **Commit-message drift guard (`.githooks/`):** Enable with `git config core.hooksPath .githooks`. Every commit message must include `[CONFIRMING: DOCS UPDATED OR NO CHANGES NEEDED]` after checking `README.md`, `docs/spec/SPEC.md`, and `skills/karyo/SKILL.md`.
5. **Independent Adversarial Review Before Committing Non-Trivial Changes:** Before committing any non-trivial change, run an independent read-only review against this 5-point checklist:
   - *Sibling Propagation Audit:* Verify every invariant fix (poison flags, 32-bit masking, metadata lookup, ABI rule, IAT handling) propagated to all sibling consumers across the repo.
   - *Duplication Audit:* Verify duplicate evaluators, VA extractors, and CFG rewriters strictly decreased and zero new helper copies were introduced.
   - *Adversarial Soundness Counterexample Audit:* Attempt to construct concrete x86 or LLVM IR counterexamples breaking the new code (poison/freeze, x86-32 wrap, multi-function modules, multi-edge PHIs, unreachable cycles, ASLR).
   - *No-Shim / Dead-Code Audit:* Confirm deprecated paths were deleted cleanly with no compatibility wrappers or stale spec/skill claims.
   - *Mechanical Gate Audit:* Run `.githooks/karyo-guard check-tree`, `.githooks/karyo-guard diff`, CMake DAG build, `ctest`, `ruff check python tests/python`, `mypy python/karyo --ignore-missing-imports`, `python3 -m compileall -q python tests/python`, `pytest`, and (on core/lifter/SMT changes) `karyo-fuzzer`. Skip local ASan+UBSan builds/runs unless explicitly requested (they run in CI).

## Build & Test Commands
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
ruff check python tests/python
mypy python/karyo --ignore-missing-imports
python3 -m compileall -q python tests/python
PYTHONPATH=build/python:python pytest tests/python -v
```

## Fuzzing & Sanitizers
Run the differential lifter/concolic fuzzer (`karyo-fuzzer`) against Unicorn + Bitwuzla (synthetic or real PE/ELF binaries via `--corpus-exe`):
```bash
./build/karyo-fuzzer --arch x86_64 --duration 60 --jobs 4
./build/karyo-fuzzer --arch x86 --duration 60 --jobs 4
./build/karyo-fuzzer --arch x86_64 --mode both --verify-smt --corpus-exe corpus-exe --duration 60 --jobs 4
./build/karyo-fuzzer --arch x86 --mode both --verify-smt --corpus-exe corpus-exe --duration 60 --jobs 4
```

To build and fuzz with AddressSanitizer + UndefinedBehaviorSanitizer (`KARYO_ENABLE_SANITIZERS=ON`, run in CI — skip locally unless explicitly requested):
```bash
cmake -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKARYO_ENABLE_SANITIZERS=ON -DKARYO_BUILD_PYTHON=OFF
cmake --build build-asan -j$(nproc)
ctest --test-dir build-asan --output-on-failure
ASAN_OPTIONS=quarantine_size_mb=32:detect_leaks=0 ./build-asan/karyo-fuzzer --arch x86_64 --duration 60 --jobs 2
ASAN_OPTIONS=quarantine_size_mb=32:detect_leaks=0 ./build-asan/karyo-fuzzer --arch x86 --duration 60 --jobs 2
```

## Key Invariants
- **Windows x86 / x86-64 focus (Phases 1–4):** All PE loading, ABI modeling, and COFF `.obj` codegen target Windows PE32 / PE32+.
- **Address Space Convention in LLVM IR:**
  - `addrspace(0)` = local register allocas & promoted stack / VM context slots.
  - `addrspace(1)` = target PE virtual memory (heap, globals, unpromoted stack, overlay-backed memory).
- **Single Source of Truth for x86 Semantics:** SLEIGH P-Code $\rightarrow$ Pre-LLVM Normalization $\rightarrow$ LLVM IR $\rightarrow$ Bitwuzla SMT. Do not duplicate x86 instruction semantics in SMT.
- **Transactional State:** Mutations to a workspace's lifted IR, overlays, or CFG happen inside explicit experiment commits/branches in `state.sqlite` + content-addressed `objects/`.
- **No Backwards Compatibility Shims:** Karyo is an unreleased framework. Backwards compatibility is bloat—never add compatibility aliases, deprecated wrappers, legacy fallbacks, or re-export shims when refactoring or changing APIs; update callers cleanly instead.
- **No Spec/Proposal References in Code Comments:** Comments must describe what the code does directly—never reference proposal numbers, roadmap phases, or spec section numbers in source code comments.
- **Strict Acyclic Layering (`CMakeLists.txt` DAG + `karyo-guard`):**
  - Core libraries form a strict acyclic DAG aggregated by `karyo_core`: `karyo_base` $\rightarrow$ `karyo_ir_analysis` (`finite_domain`, read-only) $\rightarrow$ `karyo_smt` (read-only) $\rightarrow$ `karyo_passes` $\rightarrow$ `karyo_concolic` $\rightarrow$ `karyo_project`, with `karyo_emulator`, `karyo_patcher`, and `karyo_workspace` depending only on `karyo_base`.
  - Lower layers (`karyo_smt`, `karyo_ir_analysis`, `karyo_concolic`) must never `#include` private headers from `src/passes/`.
  - `SmtEngine` must remain read-only (`const llvm::Module&`); IR mutations belong in `karyo_passes`.
  - Use a single shared IR semantics evaluator (`ir_semantics` / `smt_ir_eval`) with no duplicate IR op evaluator switches, use `!karyo.va` metadata instead of `bb_`/`sub_` name scraping, and never exceed the per-file `KARYO-ALLOW:` ratchet.
