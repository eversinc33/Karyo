# Karyo — Engineering Worklog

This file tracks milestone progress, design decisions, verification results, and next steps for future agents (SDD workflow).

---

## 2026-11-26 — Project Initialization & Architecture Spec

### Decisions Made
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
- **Interface:** No MCP. Local SQLite workspace (`target.karyo/`) + in-process OOP Python API + CLI + `skills/karyo/SKILL.md`.

### Next Steps
- Complete Phase 1 CMake scaffold, core C++ subsystems, Python OOP bindings, CLI, `SKILL.md`, and unit + end-to-end tests.
