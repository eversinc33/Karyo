# AGENTS.md — Spec-Driven Development Guide for Future Agents

Welcome to **Karyo**. This repository follows a **Spec-Driven Development (SDD)** workflow.

## SDD Documentation Layout
All SDD Markdown documents live under `docs/`:
- [docs/spec/SPEC.md](docs/spec/SPEC.md) — Source of truth for architecture, module boundaries, invariants, and phase roadmap.
- [docs/worklogs/README.md](docs/worklogs/README.md) — Index of per-milestone engineering worklogs (`docs/worklogs/NNN-*.md`).

Agent config & usage guides stay in their standard discovery locations:
- [AGENTS.md](AGENTS.md) — Repository SDD rules and invariants.
- [skills/karyo/SKILL.md](skills/karyo/SKILL.md) — Agent-facing usage skill for the Karyo OOP Python API and CLI (keep in sync whenever public API changes).

## SDD Workflow Rules
1. **Check the spec first:** Every new subsystem or public API must align with `docs/spec/SPEC.md`. If design realities force a change, update `docs/spec/SPEC.md` in the same commit.
2. **Small, verified commits:** Keep git history clean with atomic, passing commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`). Never commit failing builds or failing tests.
3. **Add a worklog in `docs/worklogs/` on every milestone:** Record what was built, commands/tests verified, key design decisions, and exact next steps so the next agent can resume immediately with zero rediscovery.
4. **Verify end-to-end:** Always run both C++ tests (`ctest --test-dir build --output-on-failure`) and Python tests (`PYTHONPATH=build/python:python pytest tests/python -v`) before committing.
5. **Commit-message drift guard (`.githooks/`):** Enable with `git config core.hooksPath .githooks`. Every commit message must include `[Docs, spec and skill updated or not relevant]` after checking `README.md`, `docs/spec/SPEC.md`, `docs/worklogs/`, and `skills/karyo/SKILL.md`.

## Build & Test Commands
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
PYTHONPATH=build/python:python pytest tests/python -v
```

## Key Invariants
- **Windows x86 / x86-64 focus (Phases 1–4):** All PE loading, ABI modeling, and COFF `.obj` codegen target Windows PE32 / PE32+.
- **Address Space Convention in LLVM IR:**
  - `addrspace(0)` = local register allocas & promoted stack / VM context slots.
  - `addrspace(1)` = target PE virtual memory (heap, globals, unpromoted stack, overlay-backed memory).
- **Single Source of Truth for x86 Semantics:** SLEIGH P-Code $\rightarrow$ Pre-LLVM Normalization $\rightarrow$ LLVM IR $\rightarrow$ Z3. Do not duplicate x86 instruction semantics in Z3.
- **Transactional State:** Mutations to a workspace's lifted IR, overlays, or CFG happen inside explicit experiment commits/branches in `state.sqlite` + content-addressed `objects/`.
