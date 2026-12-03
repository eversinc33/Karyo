# Karyo Feature Proposal 01 — Agent-Ergonomic Devirtualization & Custom-Pass Primitives

**Status:** Draft Proposal  
**Origin:** Lessons learned while building a custom devirtualizer (`examples/vm-eac/devirtualize.py`) against an EasyAntiCheat (EAC)-style x64 kernel-driver VM (`r12`-anchored context, SplitMix64 hash-collision opaque predicates, correlated boolean-cone `select` dispatchers, and shared handler epilogues).

---

## Motivation

Karyo's core thesis—providing composable C++20/Python primitives rather than a rigid black-box devirtualizer—worked well on a non-trivial custom kernel VM, scaling to `15,788` explored nodes, `145` virtual states, `12` recovered subfunctions, and `3.8s` COFF/PE binary patching.

However, four friction points repeatedly slowed agent iteration or forced brittle workarounds:
1. **Cross-state target pollution (`force_succ`) vs. fragile metadata survival (`resume_ir`):** Feeding resolved targets back per `from_va` via `force_succ` cross-wired shared VM handler epilogues across unrelated virtual states (`36,492` IR lines / `249 KB` `.karyo`), whereas `resume_ir` relies on `!karyo.site` metadata (which `simplifycfg` can strip when tail-merging blocks) and a limited C++ `collect_finite_targets_from_val` walker.
2. **Regex surgery over multi-megabyte textual `.ll` IR:** Writing non-trivial custom passes (Tarjan SCC checks over SSA def-use graphs, multi-predecessor switch-default pruning, vector `<2 x i64>` opaque-predicate folding, lockstep loop evaluation) required ~1,800 lines of regex text manipulation where a single duplicate switch-case edit broke LLVM's PHI verifier.
3. **Opaque `vm_exits == 0` failures on stack/return mismatches:** When `VMEXIT` succeeded (`0x14046d173 -> 0x140002751`) but the native `ret` at `0x140002764` popped `[stack_top - 0x218]` (`%rdx + const`) instead of `sentinel_va`, `ConcolicReport` reported `vm_exits = 0` with zero visibility into executed `RET` sites or `RSP` deltas.
4. **Unbounded Z3/CoBRA pass runtimes & over-eager arena promotion:** Running `cobra_mba` or Z3 cone passes on 30k-line modules stalled with no timeout/budget, and `promote_memory_arena` hijacked mixed `stack_va + cond * (global_va - stack_va)` expressions into OOB `addrspace(0)` GEPs that defeated `SROA` on the entire `65 KB` `%karyo_cstack` alloca.

The five proposals below address each gap directly in Karyo's C++ core and OOP Python API while preserving all SDD invariants in [SPEC.md](spec/SPEC.md).

---

## Proposal 1: First-Class Site-Scoped Indirect Target API (`site_targets` & `JumpIndirectSiteInfo`)

### Problem
- `CallBoundarySpec::force_succ` (`dict[int, list[int]]`) keys targets only by native instruction `from_va`, broadcasting targets across every `(addr, vpc, rsp, state_hash)` visit and leaving `.fswdef` open switches alive.
- `resume_ir` matches sites via `!karyo.site !{!"<block_name>"}` instruction metadata, which LLVM passes like `SimplifyCFG` (hoisting/sinking common tails) can drop or merge, and requires Python callers to rewrite IR instructions just to communicate a target list `[va_0, va_1]` back to `ExplorerSession::resume()`.

### Proposed Design
1. **Metadata-Proof Site Identity in IR:**
   Add an explicit 3rd `immarg`-like constant operand `site_id` (`uint64_t`) to `@karyo.jump_indirect(i64 %target, i64 %from_va, i64 %site_id)` (and `@karyo.rsp_site(i64 %rsp, i64 %site_id)`). Because two sites have distinct constant `site_id`s (`1, 2, ...`), LLVM `SimplifyCFG` will **never** tail-merge two distinct unresolved sites or drop their identity during optimization.
2. **Structured Open-Site Inspection on `ConcolicResult`:**
   Expose `res.jump_indirect_sites: list[JumpIndirectSiteInfo]` in C++ and Python:
   ```python
   @dataclass(frozen=True)
   class JumpIndirectSiteInfo:
       site_id: int
       block_name: str
       from_va: int
       vpc: int
       rsp: int
       state_hash: int
       is_call_xfer: bool
       is_tail_call: bool
       target_ssa_name: str  # e.g. "%2113" or "5373350259" in `res.ir`
   ```
3. **Direct Per-Site Target Injection on `explore_concolic`:**
   Accept `site_targets: Mapping[int | str, Sequence[int]] | None = None` (keyed by `site_id` or `block_name`, plus `complete: bool = True` default) directly on `proj.explore_concolic(..., resume_from=res, site_targets=...)`:
   - `1` target $\rightarrow$ emits a direct branch (`enqueue_target`) with **no** `SwitchInst` and **no** `.fswdef` block.
   - $\ge 2$ targets $\rightarrow$ emits a closed `SwitchInst` scoped strictly to that `site_id`'s `ConcolicState`.
   - Zero cross-site state pollution even when 50 virtual states share one native `jmp rax` gadget.

---

## Proposal 2: Native C++ Boolean-Domain Cone Evaluator (`eval_boolean_cone`)

### Problem
Modern protectors (including EAC and LLVM-obfuscated dispatchers) lower multi-way `cmov`/`select` dispatchers into branchless arithmetic cones over `{0, 1}` leaves:
$$\text{target} = \text{base} + \Delta_1 \cdot c_1 + \Delta_2 \cdot c_2, \quad c_i \in \{0, 1\}$$
often vectorized by LLVM's SLPVectorizer into `<2 x i64>` / `<2 x i32>` operations with correlated conditions. Karyo's current `collect_finite_targets_from_val` ([concolic_explorer.cpp](../src/concolic_explorer.cpp#L579)) rejects any `BinaryOperator` where both operands have $>1$ possible values (`la.size() > 1 && rb.size() > 1`) and treats shared subexpressions as independent Cartesian products (over-approximating correlated `select`s).

### Proposed Design
1. **C++ `eval_boolean_domain_cone(llvm::Value* root, const BooleanConeOptions& opts)`:**
   - Co-inductively identifies provably `{0, 1}` SSA values (`i1`, `icmp`, `and X, 1`, `lshr i64 X, 63`, `zext`/`trunc` of `{0, 1}`, `{0, 1}`-preserving `and`/`or`/`xor`/`mul`/`select`, and inductive loop/diamond `PHINode`s whose non-self incoming values are `{0, 1}`).
   - Evaluates bounded cones ($\le 14$ `{0, 1}` leaf bits; memoized topological order supporting scalar `i8..i128` and 2-lane `<2 x i32>`/`<2 x i64>` vectors) in exact lockstep so correlated leaves never produce infeasible cross-terms.
   - Fails closed (`std::nullopt`) in `strict_01 = true` mode whenever an unconstrained non-boolean leaf (such as a 64-bit pointer PHI) enters the cone.
2. **Automatic Integration + Python Binding:**
   - Wire `eval_boolean_domain_cone(..., /*strict_01=*/true)` directly into `ConcolicExplorer::drain_worklist_and_z3_rounds()` and `resume()` so arithmetic `select` dispatchers resolve inside C++ in `<1 ms` without round-tripping textual IR to Python.
   - Expose `ir.eval_boolean_cone(inst_or_val, strict_01: bool = True) -> Optional[list[int]]` in Python so target-specific scripts can inspect candidate jump targets (`classify_eac_stub`, RVA + `image_base` checks) before injecting them via `site_targets`.

---

## Proposal 3: Graph-Level SSA Inspection & PHI-Safe CFG Mutation Verbs

### Problem
`ir.blocks` / `IRInstruction` currently expose flat per-block instruction lists without SSA def-use chains, predecessor/successor lists, dominance queries, or SCC membership, and lack CFG-simplifying verbs for conditional branches and `switch` defaults. Agents writing custom passes fall back to `ir.apply_pass(str -> str)` regex scripts over textual `.ll`, which are slow on 30k-line modules and prone to breaking LLVM's SSA/PHI invariants (e.g., changing predecessor multiplicity between `switch` cases and `default:`).

### Proposed Design
1. **Read-Only SSA & CFG Graph Queries on `LiftedIR`:**
   - `bb.preds -> list[str]`, `bb.succs -> list[str]`
   - `ir.def_of(ssa_name: str) -> Optional[IRInstruction]` and `ir.users_of(ssa_name: str) -> list[IRInstruction]`
   - `ir.sccs() -> list[set[str]]` (Tarjan SCCs over both the basic-block CFG and the SSA def-use graph, enabling 3-line loop-variant cycle guards in custom opaque-predicate passes)
   - `ir.dominates(bb_a: str, bb_b: str) -> bool`
2. **New Invariant-Preserving Mutation Verbs (`ir_verbs.cpp`):**
   - `ir.fold_icmp(inst: IRInstruction, value: bool) -> bool`: Replaces an `icmp` (or `<N x i1>` lane) with `true`/`false`.
   - `ir.fold_branch(term: IRInstruction, take_true: bool) -> bool`: Rewrites conditional `br i1 %c, label %T, label %F` into unconditional `br label %dst`, calling `dead_succ->removePredecessor(bb)` automatically so destination PHIs stay 100% valid.
   - `ir.prune_switch_default(sw_inst: IRInstruction, fallback_case_val: Optional[int] = None) -> bool`: Redirects a `SwitchInst`'s unreachable/covered `default:` edge to an existing case block while removing **at most one** matching case arm (`removePredecessor` on the old `default:` block only), preserving exact predecessor multiplicity on every PHI node.
   - `ir.prune_covered_switches() -> int`: Built-in pass combining Proposal 2 (`eval_boolean_domain_cone` with `strict_01=True`) + `prune_switch_default` across all switches in the module.

---

## Proposal 4: `CPUI_RETURN` & Stack-Balance Telemetry on `ConcolicReport`

### Problem
`ConcolicReport::vm_exits` only increments when `CPUI_RETURN` pops `opts.sentinel_va` (`0x500000FFFF` at `[opts.stack_top]`). When a virtualized function:
- inlines a helper/subfunction call that was missed by `custom_call_fn`,
- exits through a shared `.text` epilogue whose frame size differs from `stack_top - rsp`, or
- xors/adds a key to its stacked return address,

`CPUI_RETURN` falls through to `handle_control_transfer`, emitting `@karyo.jump_indirect` or an indirect call while `vm_exits` remains `0`. Agents currently have no direct diagnostic showing *that* a native `RET` was reached or *by how many bytes* `RSP` missed `stack_top`.

### Proposed Design
Add `ret_sites: list[ConcolicRetSite]` to `ConcolicReport` / `ConcolicResult`:
```python
@dataclass(frozen=True)
class ConcolicRetSite:
    ret_va: int                 # Address of the x86 RET instruction (e.g. 0x140002764)
    from_vpc: int               # Active VPC (0 if native epilogue after VMEXIT)
    rsp_at_ret: Optional[int]   # Concrete RSP before pop (e.g. 0x5000000FFDE8), or None if symbolic
    stack_top_delta: Optional[int]  # rsp_at_ret - opts.stack_top (e.g. -0x218; 0 means balanced!)
    outcome: str                # "vm_exit_sentinel" | "internal_ret" | "symbolic_indirect" | "unmapped"
    target_va: Optional[int]    # Concrete popped target VA if concrete
    target_expr_preview: str    # Compact LLVM value summary if symbolic (e.g. "add i64 %rdx, -8425870809619693386")
```
With `res.ret_sites`, an agent immediately sees in one turn:
> `ConcolicRetSite(ret_va=0x140002764, from_vpc=0, rsp_at_ret=0x5000000ffde8, stack_top_delta=-0x218, outcome="symbolic_indirect", target_expr_preview="add i64 %rdx, -8425870809619693386")`

pinpointing both the `VMEXIT` epilogue and the exact `-0x218` frame offset without manual bitcode archeology.

---

## Proposal 5: Provably-Inbounds Arena Promotion & Pass Execution Budgets

### Problem
1. **Arena Promotion Pointer Hijacking ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L1623-L1639)):** `promote_memory_arena` rewrites any `addrspace(1)` access at `c_base + dyn_part` whenever `c_base` falls inside `[base_va, base_va + size)`, without bounding `dyn_part`. Branchless pointer selects (`stack_va + cond * (global_va - stack_va)`) are rewritten into `getelementptr inbounds i8, ptr %karyo_cstack, i64 -87955558906216` (`addrspace(0)`), simultaneously introducing LLVM `poison` on global memory accesses and blocking `SROA` across the entire `[65576 x i8]` `%karyo_cstack` alloca.
2. **Unbounded Pass Latency:** `cobra_mba`, `z3_opaque_pred`, and `z3_indirect_br` iterate over every candidate instruction/branch in a module with no total wall-clock budget or cone cap, stalling scripts when accidentally invoked on pre-convergence 30k-line modules.

### Proposed Design
1. **Range-Checked `promote_memory_arena`:**
   - Use `llvm::computeKnownBits(dyn_part, dl)` / `llvm::ConstantRange` (plus recursive range bounds over `SelectInst`, `PHINode`, `ZExt`, `And`, `Add`, `Mul`) to verify `0 <= (bva - base_va) + dyn_part` and `(bva - base_va) + dyn_part + access_sz <= size` for **every** possible runtime value before promoting `addrspace(1)` $\rightarrow$ `addrspace(0)`.
   - Leave mixed stack/global `select` pointers in `addrspace(1)` (or split `load`/`store` across the `select` condition when one arm is provably in-arena and the other is `addrspace(1)`!), allowing `SROA` to scalarize 100% of `%karyo_cstack`.
2. **Pass Execution Budgets (`PassBudget`):**
   Extend `ir.run_passes(pipeline, timeout_ms: Optional[int] = None, max_z3_queries: Optional[int] = None) -> PassRunReport`:
   - Enforce a cooperative wall-clock deadline (`std::chrono::steady_clock`) and query counter across `CoBRAMBAPass`, `OpaquePredicatePass`, and `IndirectBranchResolvePass`.
   - When the budget is reached, commit all proven rewrites completed so far, leave remaining expressions untouched (sound no-op), and set `report.budget_exhausted = True` (`queries_run`, `rewrites_applied`, `elapsed_ms`).

---

## Suggested Implementation Priority

| Priority | Proposal | Effort | Impact on Agent Devirtualization Workflows |
| :---: | :--- | :---: | :--- |
| **P0** | **Proposal 5.1** (Range-checked `promote_memory_arena` + mixed `select` load/store splitting) | Small (~80 LOC C++) | Fixes silent `addrspace(1)` memory corruption and unlocks full `SROA` elimination of `%karyo_cstack`. |
| **P0** | **Proposal 1** (`site_id` operand + `JumpIndirectSiteInfo` + `site_targets`) | Medium (~220 LOC C++/Py) | Eliminates `force_succ` cross-state CFG explosion (`10x` smaller IR & instant Hex-Rays decompilation). |
| **P1** | **Proposal 2** (C++ `eval_boolean_domain_cone` in `ConcolicExplorer` + Python helper) | Medium (~250 LOC C++) | Resolves correlated scalar & `<2 x i64>` arithmetic `select` dispatchers natively in C++ in `<1 ms`. |
| **P1** | **Proposal 4** (`ConcolicRetSite` stack/return diagnostics on `ConcolicReport`) | Small (~90 LOC C++/Py) | Turns mysterious `vm_exits == 0` stalls into immediate single-turn root causes. |
| **P2** | **Proposal 3 & 5.2** (SSA/CFG graph queries, `fold_branch`/`prune_switch_default` verbs, `PassBudget`) | Medium (~350 LOC C++/Py) | Replaces brittle 1,500-line regex passes with fast, SSA/PHI-verified graph transforms and bounded SMT passes. |
