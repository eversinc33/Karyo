# AGENTS.md — Spec-Driven Development Guide for Future Agents

Welcome to **Karyo**.

## SDD Documentation Layout
Markdown documentation lives under `docs/`:
- [docs/spec/SPEC.md](docs/spec/SPEC.md) — Source of truth for architecture, module boundaries and invariants.

Agent config & usage guides stay in their standard discovery locations:
- [AGENTS.md](AGENTS.md) — Repository rules and invariants.
- [skills/karyo/SKILL.md](skills/karyo/SKILL.md) — Agent-facing usage skill for the Karyo OOP Python API and CLI (keep in sync whenever public API changes, enforced by git commit hook).

## Development Workflow Rules
1. **Check the spec first:** Every new subsystem or public API must align with `docs/spec/SPEC.md`. If design realities force a change, update `docs/spec/SPEC.md` in the same commit.
2. **Small, verified commits:** Keep git history clean with atomic, passing commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`). Never commit failing builds or failing tests.
3. **Verify end-to-end:** Always run both C++ tests (`ctest --test-dir build --output-on-failure`) and Python tests (`PYTHONPATH=build/python:python pytest tests/python -v`) before committing.
4. **Commit-message drift guard (`.githooks/`):** Enable with `git config core.hooksPath .githooks`. Every commit message must include `[CONFIRMING: DOCS UPDATED OR NO CHANGES NEEDED]` after checking `README.md`, `docs/spec/SPEC.md`, and `skills/karyo/SKILL.md`.

## Build & Test Commands
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
PYTHONPATH=build/python:python pytest tests/python -v
```

## Fuzzing & Sanitizers
Run the differential lifter/concolic fuzzer (`karyo-fuzzer`) against Unicorn + Z3:
```bash
./build/karyo-fuzzer --arch x86_64 --duration 60 --jobs 4
./build/karyo-fuzzer --arch x86 --duration 60 --jobs 4
```

To build and fuzz with AddressSanitizer + UndefinedBehaviorSanitizer (`KARYO_ENABLE_SANITIZERS=ON`):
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
- **Single Source of Truth for x86 Semantics:** SLEIGH P-Code $\rightarrow$ Pre-LLVM Normalization $\rightarrow$ LLVM IR $\rightarrow$ Z3. Do not duplicate x86 instruction semantics in Z3.
- **Transactional State:** Mutations to a workspace's lifted IR, overlays, or CFG happen inside explicit experiment commits/branches in `state.sqlite` + content-addressed `objects/`.
- **No Backwards Compatibility Shims:** Karyo is an unreleased framework. Backwards compatibility is bloat—never add compatibility aliases, deprecated wrappers, legacy fallbacks, or re-export shims when refactoring or changing APIs; update callers cleanly instead.
- **No Spec/Proposal References in Code Comments:** Comments must describe what the code does directly—never reference proposal numbers, roadmap phases, or spec section numbers in source code comments.
