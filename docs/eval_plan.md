# Karyo Agent Survey & Benchmark Plan (Deferred)

This document captures the design for an automated **Agent Survey & Capability Evaluation Harness** using `qwen3.8-flash-next` against Dockerized Karyo (`karyo:latest`).

## 1. Architecture Overview

```text
evals/agent_survey/
├── tasks/                  # 8 deterministic synthetic PE32/PE32+ task generators + ground-truth graders
├── prompts/
│   ├── system.md           # Injects skills/karyo/SKILL.md (agent has NO access to Karyo source)
│   └── survey.md           # Post-task structured JSON survey prompt
├── runner.py               # Runs qwen3.8-flash-next against Dockerized `karyo:latest` in isolated /work dirs
├── report.py               # Aggregates pass/fail, turns, tracebacks, enjoyment scores & top friction points
└── results/<timestamp>/    # Per-run transcripts, grades, survey JSONs, and summary.md
```

**Core Principle:** The surveyed agent only sees `skills/karyo/SKILL.md`, the task prompt, and `docker run --rm -v <task_work>:/work karyo ...` — never Karyo's C++/Python source code. This faithfully measures external-agent ergonomics, error messages, and `SKILL.md` accuracy.

## 2. The 8-Task Capability & UX Battery

Every task is deterministically generated from Python (exact ground truth, zero external binary dependencies, CI-verifiable generators & graders):

| ID | Target Pattern | What It Stress-Tests | Objective Grader |
| :--- | :--- | :--- | :--- |
| **T01** | Stripped PE32 (no `.pdata`), 10 funcs, 1 obfuscated | 32-bit prologue discovery, `triage(min_cc=...)`, `add_function` | Identifies exact target VA + CC |
| **T02** | x64 `__chkstk` + 5 two-table `.rdata` XOR string loops | Stack-probe modeling, `ir.blocks`, `!karyo.va`, `fold_table_load`, `read_const_bytes` | Recovers all 5 plaintext strings + XOR VAs |
| **T03** | x64 mixed-product MBA key-checker | `CoBRAMBA`, `verify_equiv`, `patch_binary`, `verify_by_emulation` | Patched PE passes Unicorn tests & shrinks IR |
| **T04** | x64 OLLVM CFF + indirect jump into PHI-heavy merge block | `resolve_indirect_jumps` diagnostics, `replace_indirect_br`, `DEOBF_CFF_PIPELINE`, `optimize_if_smaller` | Recovers full CFG + valid verified IR |
| **T05** | x64 algebraic opaque predicates + dead decoy paths | `DEOBF_Z3_PIPELINE`, `experiment()` + `verify_equiv()` commit gate | Eliminates opaque branches + commits proven IR |
| **T06** | x64 runtime `.data` table unpacker + target function | `emulate(watch_write_ranges=..., snapshot_ranges=...)` -> `OverlayMap` -> `fold_overlay` | Recovers unpacked constant output |
| **T07** | x64 custom rolling-cipher pattern (no built-in C++ pass) | `ir.blocks` + `IRValue` def-chains + closed mutation verbs / `CustomPass` + `replace_ir` | Folds custom cipher cleanly & verifies IR |
| **T08** | x64 mini bytecode VM (VPC + rolling key + handler table) | `ConcolicConfig`, `explore_concolic`, `promote_memory_arena`, `patch_binary` | Devirtualizes & patches PE matching Unicorn oracle |

## 3. Execution + Survey Loop (Per Task)

1. **Setup:** Generate `sample.exe` into a fresh temp `/work` directory.
2. **Solve Phase:** Give `qwen3.8-flash-next` a bounded budget (e.g., max 15 tool turns, 3 min timeout) with a single `run_docker_karyo(cmd)` tool (running inside `karyo:latest` with `-v <task_work>:/work`). Log every command, stdout/stderr, and Python traceback.
3. **Objective Grade:** Run `task.grade(work_dir, agent_answer)` checking exact answers, patched PE execution in Unicorn, and workspace commit history.
4. **In-Context Survey Phase:** Immediately follow up in the same conversation with `survey.md`, requiring strict JSON:

```json
{
  "enjoyment_score": 1,
  "skill_doc_accuracy": 1,
  "confidence_in_solution": 1,
  "what_worked_well": ["..."],
  "friction_points": [
    {"api": "...", "symptom": "...", "error_or_quote": "...", "severity": "blocker|annoying|minor"}
  ],
  "missing_features": [
    {"feature": "...", "why_it_would_have_helped": "..."}
  ],
  "skill_md_gaps": ["..."]
}
```

## 4. Aggregated Report & Iteration Loop (`report.py`)

Produces `evals/agent_survey/results/<run_id>/summary.md`:
- **Scorecard table:** Task | Pass/Fail | Turns | Tracebacks | Enjoyment | Doc Accuracy | Top Friction
- **Ranked Friction Board:** Deduplicates issues across tasks by `frequency x severity`.
- **Run-over-Run Diff:** Compares the current survey against the previous baseline to verify measurable improvement after Karyo/SKILL.md changes.
