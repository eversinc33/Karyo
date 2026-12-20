# Contract-First Adversarial Engineering (CFAE)

*Measure first. Lock contracts. Fan out cleanly. Attack the diff. Ratchet every invariant.*

CFAE is an agentic engineering methodology designed for complex, soundness-critical codebases. It replaces ad-hoc trial-and-error and prose-only guidelines with **locked interfaces**, **strictly disjoint parallel execution**, **mechanical architecture ratchets**, and **independent adversarial review**.

---

## Core Principles

1. **Falsify Before Building:** Never implement a fix or abstraction based on speculation. Reproduce the exact failure, profile the actual bottleneck, or run a minimal empirical probe first—confirm the real blocker before writing production code.
2. **Composable Primitives Over Whack-a-Mole:** Fix root causes in the owning declarative layer. Never add target-specific heuristics, one-off special cases, or compatibility shims to core engines when a general primitive or higher-layer composition solves the class of problems cleanly.
3. **Compiler-Enforced Acyclic DAG:** Structure the repository into separately compiled units arranged in a strict acyclic dependency DAG (e.g., CMake library targets, Cargo workspace crates, Go packages, Bazel targets, TypeScript project references) with private internal headers/modules and explicit visibility. Separate read-only analysis units from mutating transform units at the build-target and type boundary (`const` / immutable views) so upward imports, dependency cycles, or cross-layer mutations fail to compile or link—making architectural violations mechanically impossible rather than convention-based.
4. **One-Way Mechanical Ratchets:** Prose rules erode over time; mechanical gates do not. Complement the compiler-enforced DAG with pre-commit/CI guard scripts for invariants the build system alone cannot express (single-owner evaluators, banned anti-patterns, per-file allowlist ratchets, docs-sync checks) so fixed bug classes and duplication cannot regress.
5. **Tiered Model Allocation:** Use high-reasoning models for architecture, contract locking, subtle debugging, and adversarial review; use faster/lighter models for tightly-scoped parallel implementation workers operating against locked contracts.
6. **Independent Verification Over Self-Certification:** The author who writes a change must never be the sole judge of its soundness. Every non-trivial change passes an independent read-only adversarial review plus automated tests/oracles before committing.

---

## The CFAE Loop

### Phase 0 — Empirical Probe & Spec Check
1. Read the repository's source-of-truth spec (`SPEC.md`, `AGENTS.md`, architecture docs) and verify which layer owns the concept.
2. Reproduce or measure the exact phenomenon (minimal failing test, timing breakdown, or diagnostic probe). Confirm the bottleneck/root cause empirically—if a hypothesis is falsified, revise the plan before touching code.
3. Identify any existing negative/soundness tests in the affected subsystem so new behavior never silently weakens a fail-closed invariant.

### Phase 1 — Contract-First Interface Locking
Before dispatching any implementation work:
1. **Lock shared boundaries on the coordinator first:** edit shared headers, constants, enum/struct contracts, and public signatures upfront so every worker compiles against the exact same ABI/API on the first build.
2. **Partition file ownership into 100% disjoint sets:** assign each parallel workstream an explicit allowlist of files. No two workers may edit the same file, and workers must ask before touching any file outside their allowlist.
3. **Centralize build/test/VCS ownership:** workers implement and return a concise summary of edits and edge cases; only the coordinator runs builds, formatters, test suites, and `git` commands (preventing build-directory races and partial commits).

### Phase 2 — Disjoint Parallel Fan-Out
1. Dispatch independent workstreams in parallel (preferring lighter/faster models for clearly specified worker briefs).
2. Every worker brief must specify:
   - Exact file ownership list (and explicit prohibition on touching other files or running build/git commands).
   - Locked interface signatures, invariants, and fail-closed edge cases.
   - Explicit anti-duplication & hygiene constraints (reuse shared helpers, no shims, no dead code, no spec/phase numbers in source comments).

### Phase 3 — Convergence, Tests, Docs & Mechanical Gates
Once all workers finish:
1. **Write both positive and adversarial negative tests:** every new feature or invariant fix gets unit/integration tests covering both the intended win *and* fail-closed counterexamples (boundary widths, overflow/poison/UB, aliasing, concurrency, error paths).
2. **Keep docs & stubs in sync in the same commit:** update architecture specs, agent skills, READMEs, and type stubs alongside the code.
3. **Run the full mechanical gate suite:** formatter (`clang-format` / linter), build, unit & integration tests, and repository guard scripts (`check-tree`, `diff`).
4. **Verify against independent oracles where available:** formal equivalence solvers (SMT), differential emulators, reference interpreters, or property/fuzz tests.

### Phase 4 — Independent 5-Point Adversarial Review
Before committing any non-trivial change, send the full diff to an **independent read-only reviewer** (reuse the same reviewer across rounds on a task so it retains full context) tasked with breaking the change across five mandatory audits:

1. **Sibling Propagation Audit:** Did every invariant fix (masking, poison/UB rules, metadata lookup, aliasing, ABI handling, option wiring) propagate to *all* sibling consumers across the codebase?
2. **Duplication Audit:** Did duplicated logic strictly decrease, with zero new copy-pasted evaluators, helpers, or switches introduced?
3. **Adversarial Soundness Counterexample Audit:** Actively attempt to construct concrete inputs, edge cases, or concurrency interleavings that break the new code (boundary values, wraparound, cycles, multi-edge joins, uninitialized/poison values, thread-safety/shared mutable state, error rollback).
4. **No-Shim / Dead-Code / Hygiene Audit:** Confirm deprecated paths were deleted cleanly with zero compatibility wrappers, fallback shims, stale docs, or spec/phase references in code comments.
5. **Mechanical Gate Audit:** Verify all guard checks, dependency DAG boundaries, formatting, and test suites pass cleanly.

- The reviewer must return **`PASS`** or **`FAIL`** with concrete `file:line` citations and concrete counterexamples.
- Fix every blocking finding, add a regression test for the counterexample, and re-submit to the reviewer until **`PASS`**.

### Phase 5 — Atomic Commit & One-Shot Evaluation
1. Commit small, atomic, passing commits (`feat:`, `fix:`, `refactor:`, `perf:`, `test:`, `docs:`). On `fix:` commits, record the owning layer and what local hack was avoided (`Root cause: <layer>; local patch avoided: <...>`).
2. When evaluating against a real-world benchmark or target after implementation, **evaluate once and report cleanly**—record metrics and any newly exposed blockers in a separate plan rather than drifting into unapproved iterative chasing.

---

## Bootstrapping CFAE in Any Repository

When adopting CFAE in a new project, establish five lightweight artifacts:
1. **Build-Enforced Module DAG (`CMakeLists.txt` / `Cargo.toml` workspace / Bazel / packages):** Separate layers into distinct compiled units with explicit one-way dependencies and private internal visibility (separating read-only analysis from mutating passes) so layering violations break compilation/linking immediately.
2. **`docs/spec/SPEC.md`:** Single source of truth for architecture, module DAG boundaries, and invariants.
3. **`AGENTS.md`:** Concise repository rules, build/test commands, key invariants, and the 5-point adversarial review checklist.
4. **`.githooks/<project>-guard` (+ `pre-commit` / `commit-msg` hooks):** Mechanical script checking layering imports, banned anti-patterns, duplicate switches, allowlist ratchets, doc-sync confirmation, and `fix:` root-cause lines.
5. **Local scratch plan (e.g., `docs/next_plan.md` in `.git/info/exclude`):** Tracks empirical findings and queued primitives without polluting version control.
