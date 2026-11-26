# Karyo — Engineering Worklogs

Chronological log of completed SDD milestones, architectural decisions, verification results, and next concrete tasks.

## Milestones
1. [001-phase1-foundation.md](001-phase1-foundation.md) — **2026-11-26:** Project initialization, C++20/CMake scaffold, vendored Ghidra SLEIGH, PE32/PE32+ loader, `OverlayMap`, Zydis CFG/triage, SLEIGH $\rightarrow$ clean LLVM 19 lifter, `OverlayConstantFold` & `MBASimplify` passes, COFF `.obj` emission, SQLite experiment DAG, and Python OOP API + CLI.
2. [002-phase2-passes-and-patcher.md](002-phase2-passes-and-patcher.md) — **2026-11-26:** Phase 2 LLVM passes (`StackPromotion`, `PartialRegCleanup`, `CFFUnflatten`), SLEIGH intra-block `CMOVcc` fix, `raw_state_abi` + Zydis GPR ABI shim generator, COFF mini-linker & ASLR-safe PE detour patcher, and Unicorn x86-64 differential execution E2E tests.
3. [003-phase3-z3-engine.md](003-phase3-z3-engine.md) — **2026-11-26:** Phase 3 LLVM IR $\rightarrow$ Z3 lifter (`QF_BV` + `Array` + `UF`), fuzz-then-prove `verify_equiv` with 64-bit counterexample extraction, `OpaquePredicatePass`, `IndirectBranchResolvePass`, and interleaved CFG $\leftrightarrow$ LLVM $\leftrightarrow$ Z3 indirect-jump recovery.
4. [004-phase4-vm-devirt.md](004-phase4-vm-devirt.md) — **2026-11-26:** Phase 4 Unicorn micro-emulator & memory snapshot overlays, `VMContextPromotionPass`, Futamura `devirtualize_vm` bytecode specializer, built-in differential testing, and 3 end-to-end custom VM devirtualization suites (`StackVM`, `RegTableVM`, `EncryptedBytecodeVM`).
5. [005-phase4-5-real-world-hardening.md](005-phase4-5-real-world-hardening.md) — **2026-11-26:** Phase 4.5 real-world malware evaluation & hardening across Lumma Stealer, ANELLDR, and Remus Stealer, relocated-PE `verify_by_emulation` (`InputCase` API + `verify-emu` CLI), and Phase 5 backlog (`CoBRA` MBA integration).
