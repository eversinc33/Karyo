---
name: karyo
description: Headless Windows PE (x86/x86-64) reverse engineering and deobfuscation using the Karyo OOP Python API. Use when analyzing, triaging, lifting to LLVM IR, folding constant overlays, experimenting with deobfuscation passes, compiling Windows COFF object files, and performing composable VM analysis and concolic devirtualization.
---

# Karyo Agent Playbook

For Android static inspection only, use `from karyo_android import analyze` and `analyze(path)` per [the Android guide](../../docs/android.md). Keep member paths and ABI labels, inspect `warnings`, and treat IL2CPP matches as header checks only. Do not apply the Windows PE workflow below to APK, DEX or ELF.

For optional ARM lifting, run `python -m pip install ".[arm-llvm]"`. Use `analyze(path, symbol="sum_two", lift=True)` and read `llvm_ir` from the selected library. Use `va` instead of `symbol` for a link-time address. For multi-library APKs, specify the exact `member`. CLI: `python -m karyo_android app.apk --member lib/arm64-v8a/libdemo.so --symbol sum_two --llvm > sum.ll` emits verified LLVM text instead of the default JSON. Parameters default to the first two GPRs: R0/R1 (`i32`) for ARM/Thumb or X0/X1 (`i64`) for AArch64; `arg_count` (2..4 ARM32, 2..8 AArch64) adds R2/R3 or X2..X7. Require complete, bounded return paths (acyclic by default). Treat IR as an integer return projection, not a recovered signature or replacement function. No execution or JIT.

For the [tiny_vm fixture](../../examples/android/tiny_vm.S), use `analyze(path, symbol="tiny_vm", count=19, unroll=5, native=True, decompile=True)`. Read `pseudocode`, `llvm_ir` and `native` on the selected library. `unroll=0` still rejects cycles. `--unroll N` limits visits per block on each trace (1..64), retaining fixed stack offsets; without `path_split`, encountered conditions and indirect targets must be statically determined. `--inline-depth N` (1..8) inlines known local direct ARM32/Thumb/AArch64 calls and proven singleton local indirect calls within the selected bytes. Writable-global scratch joins must retain the union of byte may-write records from every predecessor, including possible writes across inlined callees. A may-written byte is unknown unless every incoming path supplies an equal or PHI-mergeable IR byte value. Reject loads of unknown may-written bytes with the existing `partial prior store` diagnostic, never fill missing predecessor values from ELF/BSS. Preserve may-write records through nested joins and single-predecessor copies; only later stores defining every requested byte restore readability, not partial overwrites. Keep fully defined byte PHIs and unrelocated ELF/BSS initial reads at distinct never-written addresses. Register/stack joins and join-free per-trace `_unroll` behavior stay unchanged. This adds no public API, per-predecessor initial-value filling, full cross-function ABI/global runtime-state modeling or general all-path equivalence solving. Indirect address facts propagate across reachable basic blocks and union up to 8 values only for bindings defined on every incoming path. Masked-index analysis permits exactly one unknown-operand transfer: `INT_AND` with one unknown integer and one proven complete finite mask set. Enumerate all submasks of every mask at the output width, charging every candidate to the shared work budget, and retain only a complete union of at most 8 values. Zero, sparse and high-bit masks work in either operand position under this contract. Two finite operands must keep exact Cartesian evaluation, never expand into arbitrary submasks. Other unknown-operand operations remain unknown. Acyclic indirect jumps retain all proven local alternatives as explicit integer-equality branches, with edge-specific SSA predecessors; emitted dispatch blocks count toward the 1024-block limit. Unknown, out-of-listing or over-limit alternatives fail closed rather than being truncated. Indirect calls still require a singleton target and explicit inlining; multi-target `CALLIND` remains rejected. Read-only tables may supply 1/2/4/8-byte little-endian values only from complete finite address sets of at most 8 values, with every byte uniquely mapped, file-backed and unrelocated. Any unknown, writable, BSS, overlapping, relocated or out-of-range candidate revokes the entire load fact. The projection uses integer equality/selects on the actual SSA address, not runtime memory or an inferred index bound. Relative entries use the existing scalar sign-extension/arithmetic subset. An over-8 union makes the whole binding unknown, never a truncated subset, and work-budget exhaustion fails closed. Do not infer index bounds from table length or claim general path-constraint or loop-invariant proofs. Symbolic indexes without a proven complete finite domain and relocation-symbol evaluation remain unsupported. `CALL`/`CALLIND` callee edges receive the proven integer constants still present at the call site, merging all incoming edges of the same physical callee into a complete union of at most 8 values only for bindings defined on every incoming path. With explicit `inline_depth=1..8`, local direct `CALL` or complete singleton local `CALLIND` with a distinct listed `IMARK` continuation forwards the current callee integer facts only along matched `RETURN` edges, using a bounded physical-callsite stack. Every context still shares the physical block incoming environment and its complete at-most-8-value joins, including late unknown/backedge revocation of indirect, LOAD and mode proofs. Default depth zero and unknown, multiple, nonlocal or target-equals-continuation calls still clear continuation facts. A modeled callee without a return does not make its continuation reachable. This routes integer facts without restoring old caller values, assuming saved registers or introducing ABI return summaries. Physical/context states and all work share the existing budgets, while Graph/lifter still enforce inline depth, return-link, SP and ISA checks before any output. No new public API, full cross-function ABI or stack arguments are added. `CALLOTHER` clears integer facts by default. Only the exact SLEIGH `setISAMode()` form (no output, exactly one constant userop-ID input named `setISAMode`, no other parameters) preserves them when the same finite-set analysis proves the complete TB value set equals the listing's fixed ISA bit: `{0}` for ARM or `{1}` for Thumb. Graph construction and lifting share the proven P-Code indices, revoking stale proofs at late incoming edges or backedges. Outside the matched-return exception, missing mode context, missing/unknown/mixed/mismatched TB, overlapping writes and unknown userops still invalidate facts and cause non-return paths to fail closed; `call_site` is not a blanket exemption. Returns retain the existing symbolic-link exception. With explicit inlining, the exact mode-effect form in the same real IMARK as a matched RETURN may forward the callee's current integer facts when TB is unavailable or its complete set is {0,1}; this is not recorded as a fixed-ISA proof. The final lifter still verifies the saved call-site link and SP before publishing any result. Known wrong TB, unmatched or mixed-root returns, other instruction/effect shapes and depth zero remain conservative, and unmodeled callee edges cannot borrow an enclosing return context. The scalar subset adds exact `INT_EQUAL`/`INT_NOTEQUAL` only for two known finite operands, never guessing unknown comparisons. This projects integer results, not full mode state or cross-mode/mixed-ISA listings. Only direct-only graphs without `CALLOTHER`, `LOAD` or indirect transfers bypass constant analysis; mode-only graphs still compute proofs under the existing budgets. Unmodeled ISA switches remain unsupported. Only `--native` requires a fresh `_karyo_native` on `PYTHONPATH` (`build/python`). Use `--decompile` instead of `--llvm` for pseudocode, or omit both for JSON. Dispatcher candidates are not proof of a VM.

No new public API is added for cyclic finite dispatch or exact conditional-edge facts. With `unroll>0`, a graph may contain complete proven sets of at most 8 `BRANCHIND` targets. On every arrival at a dispatch point, first use the shared LLVM-prefix static probe to prove whether the actual SSA target is constant. If constant, follow only the matching proven candidate, never a guessed first/last target. If still symbolic with a complete finite set, require `path_split=True` (`--path-split`) and split all candidates into independent paths using integer-equality `br i1` chains on the original actual target, not candidate ordinals. Each trace owns independent visits and state. On each symbolic dispatch edge, specialize only state entries holding the identical compared SSA target value, including SLEIGH PC copies, to that edge's proven address. Never infer the unknown high bits of a narrow register view; later writes replace the fact. Only the existing cyclic `_unroll` + `path_split` path gains exact conditional-edge facts, reusing indirect-edge specialization. Keep symbolic `CBRANCH` as a real `br i1` with two independent child paths. Propagate Boolean truth and equal integer constants along real comparison edges only to state entries with exact SSA identity, including real `COPY` copies. Support Boolean `zext`/`sext`, `i1 xor`/not, and constant equality proved by `eq` taken / `ne` fallthrough edges in either operand order. Only on actual symbolic `CBRANCH` child paths, LLVM `i1` AND=true proves both operands true and OR=false proves both operands false, nesting through those existing wrappers and literal `eq`/`ne` facts. Never guess either operand from AND=false or OR=true; this is not arbitrary integer bitwise inversion and leaves `BRANCHIND` unchanged. Never guess a general n-bit nonzero value to be 1 or infer unknown high bits of a wider register from a `trunc` view; overwrites naturally replace facts. All traces share the existing 1024 emitted-block budget (including dispatch-chain blocks), 100000 operations and 500000 work units shared by LLVM prefix probes, edge-fact derivation and all pending fact processing. Any over-limit or infinite trace or exhausted budget raises `ValueError` for the entire invocation, with no partial IR. No SMT path constraints, arbitrary inequality ranges, loop invariants or general infeasible-path proofs are added. These exact facts can support more flag-driven constant addresses inside handlers and eliminate one class of spurious over-limit traces, but other actually infeasible over-limit traces may still conservatively reject the entire invocation. Existing singleton rules, read-only-table, mask and completeness requirements are unchanged; multi-target `CALLIND` and unmodeled ISA effects remain rejected.

For a relocatable ELF object from a verified projection, use `from karyo_android import emit_android_object` and `emit_android_object(llvm_ir)`. It requires `_karyo_native.emit_android_object` and supports AArch64, ARM and Thumb triples; it does not link, repackage an APK or execute code.

For optional offline constraint solving, use `solve_projection()` / `find_input_for_return()` with `.[arm-smt]`. `verify_projection(reference_ir, candidate_ir, constraints=(), timeout_ms=2000, emulate=False, max_instructions=4096)` compares matching integer return signatures using shared positional inputs and one total solver budget; inspect `status` (`equivalent`/`different`), `counterexample`, and per-path `regressions`. Only reference argument constraints are allowed, not return constraints; `add nuw`/`add nsw` require explicit unsigned/signed no-overflow proofs under argument assumptions and the instruction's reachable path prefix before return filtering, not flag removal. Other unsupported poison flags remain rejected; infeasible assumptions, undefined arithmetic, unsupported instructions, timeouts and unknown results fail closed. `native=True, smt=True` (CLI `--native --smt`) gates native cleanup and adds `smt_equivalence` without running code. Explicit `verify_projection(..., emulate=True)` also needs `.[arm-emu]` and checks every regression input against both offline-emitted projections and SMT returns. `emulate_projection()` uses isolated RX code and RW private stack, rejects nonempty `stdin`, requires a balanced return within the instruction budget and reports actual executed instructions. Neither path executes target sample bytes or JIT. Return equivalence is not proof of complete machine state, correct lifting, or automatic VM handler recognition.

Karyo is a headless, standalone C++20/Python deobfuscation and devirtualization **framework** targeting **Windows PE32 / PE32+ (x86 / x86-64)** binaries. It uses a local transactional SQLite workspace (`target.karyo/`). Agents write concise Python scripts directly against `import karyo`.

> **Important — Framework, Not an Out-of-the-Box (OOTB) Deobfuscator:**
> Karyo is **not** a magic one-click unpacker or OOTB devirtualizer. Built-in pipelines (`DEOBF_STANDARD_PIPELINE`, `DEOBF_SMT_PIPELINE`) and default `explore_concolic()` settings provide general-purpose building blocks, **not** turnkey solutions for bespoke obfuscators or custom VMs.
> As an agent, you are expected to **reverse-engineer the target's protection mechanics** and **write custom passes, state/boundary hooks, and binary patches** on top of Karyo's primitives:
> - **Custom VM / Concolic Hooks:** Configure target-specific `NodeKeySpec` (`vpc_expr`, `key_exprs`, `custom_key_fn`), `CallBoundarySpec` (`custom_call_fn`, `callee_effects`, `CallEffect`, site-specific `resume_ir` / `site_targets` target harvesting via `res.resume(...)` — or `force_succ` only for non-shared native jump sites), and `MemoryArena` promotions.
> - **Custom IR Passes & Mutation Verbs:** Write target-specific IR transforms via `ir.apply_pass(fn)` / `passes.CustomPass(fn)`, structured IR queries & atomic transactions (`ir.graph()`, `ir.blocks`, `with ir.edit() as tx:`, `ir.fold_load_const`, `ir.fold_table_load`, `ir.replace_uses_with_const`, `ir.replace_indirect_br`, `ir.redirect_branch`, `ir.replace_symbol_addr`), or **native C++ LLVM 19 NewPM pass plugins** (compiled to `.so` and loaded via `karyo.load_pass_plugin("my_pass.so")`) for high-speed protector-specific logic (custom opaque predicates, hash/PRNG folding, bitsliced/custom MBAs, dispatcher clamping), freely interleaved with built-in LLVM/Karyo/CoBRA/SMT passes.
> - **Custom Overlays & Binary Patching:** Combine Unicorn micro-emulation (`proj.emulate` snapshots/write traces) with `OverlayMap` constant/mutable layers and `proj.patch_binary` (`add_imports`, `import_rewrites`, `wipe_ranges`, `!karyo.extern_syms`).

## 0. Docker-First Execution (Persistent Workspace Across Ephemeral Runs)

Prefer running Karyo inside Docker so LLVM 19, LIEF, Zydis, Unicorn, Bitwuzla, and SLEIGH work identically with zero host setup.

1. **Build the image once** (from the Karyo repository root, if `docker image inspect karyo` fails):
   ```bash
   docker build -t karyo /path/to/Karyo
   ```
2. **Always bind-mount your host case directory to `/work`** and pass `--user "$(id -u):$(id -g)"` so `target.karyo/` (the SQLite DB + content-addressed objects), scripts, and patched PEs persist on the host across ephemeral `docker run --rm` calls:
   ```bash
   # Python scripts (write your script to the mounted host directory and execute it)
   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" karyo \
     python3 /work/solve.py

   # Quick inline Python snippet (create or re-open the persisted /work/sample.karyo DB)
   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" karyo \
     python3 -c 'import karyo; p = karyo.create("/work/sample.exe", "/work/sample.karyo"); print(p.triage(5))'

   # Compile a native C++ LLVM 19 NewPM pass plugin (.cpp -> .so) using g++ + llvm-19-dev bundled in the image
   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" karyo \
     bash -c 'g++ -shared -fPIC -O2 $(llvm-config-19 --cxxflags) /work/my_pass.cpp -o /work/my_pass.so $(llvm-config-19 --ldflags --link-shared --libs)'
   ```
   > **Tip for agents:** Keep one persistent `/work/<sample>.karyo` directory across turns. Subsequent `docker run --rm` calls simply `karyo.open("/work/<sample>.karyo")` to resume experiments, overlays, and lifted IR without re-initializing or re-lifting.

## 1. Progressive Disclosure Workflow (Save Context Tokens)

Never dump raw disassembly or full LLVM IR for an entire binary. Follow this ladder, unless the user mentioned a specific function target to investigate:
1. **Initialize / Open Workspace:** `proj = karyo.create("target.exe", "target.karyo")` (or `karyo.open("target.karyo")`). If initial load time is slow (e.g., multi-MB packed/VM binaries such as VMProtect, CodeVirtualizer, or Enigma where upfront static function discovery scans large obfuscated sections), disable function discovery with `karyo.create("target.exe", "target.karyo", discover_functions=False)` — `proj.entry_point`, `proj.pdata_entries`, `proj.add_function(va)`, `proj.emulate(...)`, and `proj.explore_concolic(...)` all work without upfront discovery.
2. **Triage First:** Call `proj.triage(limit=10)` to rank functions by `obfuscation_score` (cyclomatic complexity, indirect branches, dispatcher fan-in, bitwise/MBA ratio).
3. **Inspect Structure & Prologues:** Call `proj.show_disassembly(va, mode="linear"|"cfg")` and `proj.find_bytes(b"\xf0\x0f\xb1", section=".text")` to inspect function prologues, `VMENTER` thunks, dispatchers, and VM handlers.
4. **Inspect Structure Before IR:** Call `fn.cfg().outline()` for compact block/edge JSON before lifting.
5. **Build Target-Specific Passes & Patches Transactionally:** Wrap speculative custom passes, overlays, and `explore_concolic` iterations inside `with proj.experiment("name") as exp:` so failed hypotheses auto-rollback cleanly while verified passes are committed.

### Common Blockers & Triage Map (Non-Exhaustive)

> *This table is non-exhaustive—always inspect `dev.diagnose_sites(overlay=ov)`, `dev.walk_profile`, and `ir.diagnose_residual_loads(overlay=ov)` first to identify target-specific mechanics.*

| Symptom | Likely Cause | Karyo Primitive / Next Step |
| --- | --- | --- |
| Slow `karyo.create(...)` load time on large/VM binaries | Upfront static function discovery scans multi-MB VM/protector sections | Pass `discover_functions=False` to `karyo.create("target.exe", "target.karyo", discover_functions=False)` and target functions directly via `proj.entry_point`, `proj.pdata_entries`, `proj.add_function(va)`, `proj.emulate(...)`, or `proj.explore_concolic(...)` |
| Exploration stops on an early indirect jump/call (`target_kind="symbolic"`) | Expression exceeds fast pre-LLVM P-Code `ValueFacts` budget (e.g., large MBA/hash/table cone) | Lift with `ConcolicPostOptSpec(level="minimal", keep_site_bundles=True)`, simplify `dev.ir` with LLVM passes (`mba_simplify`, `fold_luts`, `O3`, or a custom pass / `load_pass_plugin`), then continue via `dev.resume(resume_ir=ir, ...)` (do **not** guess constants via random sampling) |
| Multi-way / obfuscated comparison cone stays symbolic on a site | Multiple predicates or a small-domain input feed a complex arithmetic/table/hash mixing cone | Evaluate bounded boolean/predicate cones on lifted IR via `ir.eval_boolean_cone(...)`, `passes.FiniteSetProp`, `passes.FoldLuts`, or a custom IR pass, then pass resolved targets via `dev.resume(site_targets=..., ...)` |
| Hash-obfuscated equality compares block branch or loop folding | Bounded-domain hash checks, redundant implied hash guards, or 64-bit one-way hash compares against constant digests | Let `passes.BranchCondProp` (exhaustive narrow-domain `icmp` inversion, equality-conditioned `select`-arm folding, and implied-equality logic collapse) handle bounded and redundant hash checks first; if 64-bit one-way hash compares against unknown constants remain, write a small target-specific LLVM pass plugin (`karyo.load_pass_plugin(...)`) with an analyst-supplied constant dictionary and compose it in `ir.run_passes(...)` or `ir.prove_loop_invariants(pipeline=...)` |
| Lost stack/register state after a dynamic write (`first_rsp_lost_va` / `first_vip_lost_va` set) | Unpinned symbolic store invalidated shadow stack or widened state | Inspect `dev.diagnose_sites()` / `dev.walk_profile`; recover concrete `RSP`/GPRs from simplified IR via `dev.resume(resume_ir=ir)` (`recover_rsp_on_resume=True`, `recover_regs=True`), or tune `ConcolicMemorySpec` (`arenas`, `symbolic_store_invalidates_stack`) |
| Lost state or unexpected clobbers at a helper call | Helper was misclassified as an opaque external call, or distinct call sites merged in `NodeKey` | Add internal helpers to `CallBoundarySpec.internal_ranges` (or model them explicitly via `callee_effects` / `site_effects` / `custom_call_fn`), and enable `NodeKeySpec.hash_call_stack` / `defer_vas` where appropriate |
| Surviving `addrspace(1)` loads after post-opt | Mutable/volatile image bytes, unlocalized stack pointers, or intervening unknown writes blocking `.rdata` folding | Run `ir.diagnose_residual_loads(overlay=ov)` / `ir.inspect_global_memory(overlay=ov)`; promote constant data via `OverlayMap.add_const` + `passes.OverlayFold(trust_const=True)` / `passes.FoldLuts(trust_const=True)`, or run `passes.LocalizeStackFrame` + `passes.ForwardAllocaLoads` |
| Monolithic escaped stack frame or noisy local slots after lifting | `ptrtoint`-escaped frame prevents standard LLVM SROA/DSE on disjoint local slots | Run `passes.ScalarizeAllocas()` (or `passes.ScalarizeAllocas(assume_isolated_slots=True)` when constant-offset locals are known unaliased) followed by `SROA, InstCombine, DSE, ADCE` |
| OOM or runaway node count on large functions | Unbounded inlining/unrolling of large helpers or data pointers hashed into `NodeKey` | Exclude data sections from `NodeKeySpec.hash_regs_in_ranges`, isolate heavy helpers via `CallBoundarySpec` (`external_ranges`, `callee_effects`, `defer_vas`), and stitch independently lifted functions via `ir.link(...)` |

## 2. Core OOP API Quick Reference

```python
import karyo
from karyo import passes

# Open or create workspace (pass `discover_functions=False` if load time is slow on large/VM binaries)
proj = karyo.create("sample.exe", "sample.karyo")
# proj = karyo.create("sample.exe", "sample.karyo", discover_functions=False)
# proj = karyo.open("sample.karyo")

# Triage obfuscated functions
for entry in proj.triage(limit=5):
    print(entry.to_dict())

fn = proj.func(0x140001000)  # by VA or function name
print(fn.cfg().outline())
```

### Transactional Experiments & Overlay Constant Folding

```python
# Baseline lift committed to main
with proj.experiment("baseline") as exp:
    base_ir = fn.lift(opt_pipeline="mem2reg,dce")
    exp.commit("Initial baseline lift")

# Speculative pass with constant OverlayMap (auto-rolls back unless committed)
with proj.experiment("fold_rodata_and_o2") as exp:
    ov = fn.overlay.clone()
    ov.add_const(0x140005000, b"\x37\x13\x00\x00\x00\x00\x00\x00", label="key_table")
    fn.save_overlay(ov)

    ir = fn.lift(overlay=ov, opt_pipeline=passes.DEOBF_STANDARD_PIPELINE)
    diff = exp.diff(fn)
    # Note: `ir.verify()` checks LLVM IR structural/SSA validity (`llvm::verifyModule`); use `exp.verify_equiv(fn)` (Bitwuzla SMT)
    # or `fn.verify_by_emulation(...)` (Unicorn) to verify semantic equivalence against the original binary!
    ok, err = ir.verify()

    if ok and diff.insns_delta < 0:
        exp.commit(f"Reduced IR insns by {-diff.insns_delta}")
    else:
        exp.rollback()
```

### Branch & Target Evaluation Hierarchy (Avoid Reflexive SMT on Loops)

Do **not** reach for Bitwuzla SMT as a first step when evaluating branches or indirect targets—whole-function SMT blows up on loops (CRC/hash/copy/VM loops) and heap/aliasing state, and is only reliable on narrow local cones. Follow this strict escalation order:

1. **Concrete emulation & concolic exploration first:** `proj.emulate(...)` and `ConcolicExplorer` never call SMT on conditional branches (`indirect.use_smt=False` by default) and resolve concrete/two-valued/finite-domain targets without SMT overhead.
2. **Non-SMT IR cleanup & graph inspection second:** Prefer `passes.DEOBF_STANDARD_PIPELINE`, `passes.MBASimplify`, `passes.BranchCondProp`, `passes.FiniteSetProp`, `passes.FlagCompareFold`, `passes.OverlayFold`, and `ir.graph()` before invoking any solver.
3. **SMT last, on localized cones or final proofs:** Use `passes.SmtOpaquePred` (Cone-of-Influence sliced), `passes.SmtIndirectBr` / `ir.enumerate_indirect_targets(timeout_ms=...)` (Tier 1 static `FiniteDomain` $\rightarrow$ Tier 2 loop-immune Cone-of-Influence slice + guarded constant-overlay jump tables $\rightarrow$ Tier 3 bounded whole-function fallback), or `exp.verify_equiv(fn)` only after fast passes have simplified the IR.

```python
# 1. Baseline lift committed to main
with proj.experiment("baseline") as exp:
    fn.lift(opt_pipeline="mem2reg,stack_promote,sroa,dce")
    exp.commit("Baseline lift")

# 2. Speculative deobfuscation with SMT proof gate (prefer DEOBF_STANDARD_PIPELINE first; use DEOBF_SMT_PIPELINE when local opaque predicates/MBAs remain)
with proj.experiment("smt_deobf") as exp:
    ir = fn.lift(opt_pipeline=passes.DEOBF_SMT_PIPELINE)
    proof = exp.verify_equiv(fn)  # Fuzz-then-prove via Bitwuzla!
    if proof.equivalent:
        exp.commit(f"Proven bit-exact equivalent ({proof.status})")
    else:
        print("Counterexample:", proof.counterexample)
        exp.rollback()

# 3. Interleaved CFG <-> LLVM <-> CoI/SMT indirect jump recovery (jump tables / computed jumps)
res = fn.resolve_indirect_jumps()
print(res.cfg.outline(), res.resolved_edges, res.reasons)  # `cfg.truncated` flags incomplete CFGs

# 3b. Manual function registration & filtered triage (useful on stripped/32-bit binaries)
proj.add_function(0x401234, name="helper_fn")
top_entries = proj.triage(10, min_cc=5, section=".text")  # or `vas=[0x401234, ...]`

# 3c. Custom Python IR passes, `replace_ir`, `optimize_if_smaller`, and strict `overlay.read_bytes`
# Note: `overlay.read(va, size)` returns `Optional[bytes]` (`None` if unmapped); use `overlay.read_bytes(va, size)` or `proj.read_bytes(va, size, overlay=...)` to raise `KeyError`.
# Note: `ir.run_passes(...)` mutates the IR and returns `IRMetrics` (not `LiftedIR`).
with proj.experiment("custom_ir_pass") as exp:
    ir = fn.lift()
    ir.run_passes([passes.Mem2Reg, passes.CustomPass(lambda txt: txt), passes.CoBRAMBA(verify_smt=True, max_vars=4), passes.O1])
    kept, metrics = ir.optimize_if_smaller(passes.DEOBF_SMT_PIPELINE)
    fn.replace_ir(ir)  # or `karyo.module_from_bitcode(bc, arch, va)` / `karyo.module_from_ir(txt, arch, va)`
    exp.commit("Applied custom pass")

# 3d. Structured IR inspection (`!karyo.va` provenance), cached `IRGraph` & atomic `IRTransaction`
with proj.experiment("structured_ir_fold") as exp:
    ir = fn.lift(opt_pipeline=passes.CLEAN_LIFT_PIPELINE)
    print(ir.count_foldable(), ir.count_resolvable())  # applicability diagnostics before scanning
    g = ir.graph()  # cached O(1) snapshot; methods: g.block(name), g.inst_at(bb, idx), g.site_inst(site_id), g.instructions(), g.preds/succs, g.def_of(v), g.users_of(ins), g.sccs()
    for bb in g.blocks:
        for ins in bb.insts:
            # Properties (no parens): `ins.opcode`, `ins.type`, `ins.va` (!karyo.va), `ins.addrspace`,
            # `ins.callee`, `ins.predicate` (`icmp`/`fcmp`), `ins.flags` (`nuw`, `nsw`, `exact`, ...),
            # `ins.operands` (tuple of `IRValue`, where `v.const_int` / `v.name` / `v.is_const` are properties).
            # Methods (with parens): `ins.is_karyo_indirect_br()`, `g.instructions()`, `g.site_inst(sid)`, `g.def_of(v)`.
            if ins.opcode == "load" and ins.addrspace == 1 and ins.bitwidth == 8:
                # Safe SSA/addrspace-checked single-op verbs & graph queries (re-read `ir.blocks`/`ir.graph()` after mutating):
                #   ir.image_bounds / ir.external_call_targets / ir.extern_symbols
                #   ir.def_of(val) / ir.users_of(ins) / ir.dominates(a, b) / ir.sccs()
                #   ir.eval_boolean_cone(ins, strict_01=True)
                #   ir.fold_load_const(ins, 0x41)
                #   ir.fold_table_load(ins, base_va=0x477C94, lo=0, hi=16, overlay=proj.overlay)
                #   ir.fold_icmp(icmp_ins, True) / ir.fold_branch(br_ins, True)
                #   ir.prune_switch_default(sw_ins) / ir.prune_covered_switches()
                #   ir.canonicalize_constant_calls([(text_lo, vm_hi)]) / ir.strip_dead_timing()
                #   ir.replace_symbol_addr(call_ins, "__karyo_iat_ZwOpenKey")  # auto-applies win32_abi_db arity/CC/noreturn to __karyo_iat_* & rewrites eligible indirect calls
                #   ir.compact_stack_frame() / ir.split_overlapping_allocas()
                #   ir.replace_uses_with_const(ins, 0x41, erase=True) / ir.erase_if_dead(ins)
                #   ir.replace_indirect_br(call_or_ibr, {0x401200: "bb_401200"})  # includes PHI fixup & self-loops
                #   ir.redirect_branch(bb.terminator, "bb_old", "bb_new")
                # Or batch mutations atomically with a single verify() & rollback on failure:
                #   with ir.edit() as tx:
                #       tx.replace_const(ins, 0x41, erase=True)
                #       tx.fold_icmp(icmp_ins, True)
                #       tx.replace_symbol_addr(call_ins, "__karyo_iat_ZwOpenKey")
                #       tx.fold_branch / tx.redirect_branch / tx.replace_indirect_br / tx.prune_switch_default / tx.erase_if_dead
                pass
    exp.commit("Structured IR pass")

# 3e. Read-only Discovery & Forensics Loop (diagnose blockers before writing custom passes)
# Multi-function call/VM-entry graph & `.pdata` boundary partitioning:
cg = proj.call_graph(fn.va, max_depth=6)                 # `cg.nodes`, `cg.edges`, leaf-first `cg.bottom_up_order`
ext_ranges = proj.external_ranges_from_pdata(fn.va, [(text_lo, text_hi)])  # sibling `.pdata` callees to keep external
callees = proj.pdata_callees_in_range(fn.va, [(text_lo, text_hi)])         # inspect `is_entry_function`, `has_direct_call_from_range`

# After a probe `explore_concolic(...)`:
prof = dev.walk_profile                                  # `budget_hit`, `hot_vas`, `loop_headers` (`widened_regs`), `external_calls`
dirty = dev.dirty_blocks                                 # sorted surviving LLVM BB names touched during the latest explore/resume round
for b in dev.diagnose_sites(overlay=ov):                 # or `dev.ir.diagnose_indirect_sites(overlay=ov, site_id=...)`
    print(b.site_id, b.reason, b.blocking_sources, b.suggestion)
for c in dev.ir.inspect_global_memory(overlay=ov):       # `readonly_table`, `atomic_lock`, `arena_candidate`, `shared_global`
    print(hex(c.base_va), hex(c.size_bytes), c.classification, c.suggestion)
loads = dev.ir.diagnose_residual_loads(overlay=ov)       # groups surviving `addrspace(1)` loads by exact failure reason
for g_ld in loads.groups:
    print(g_ld.reason, g_ld.count, g_ld.blockers, g_ld.suggestion)

# 3f. Default pattern: inspect open `@karyo.jump_indirect` sites via `ir.graph()` (never regex-scrape `ir.text`)
# Remember: `g.instructions()`, `g.site_inst(sid)`, `g.def_of(v)`, and `ins.is_karyo_indirect_br()` are METHODS,
# while `ins.operands`, `ins.opcode`, `ins.callee`, and `v.const_int` are PROPERTIES.
g = dev.ir.graph()
targets = {}
for site in dev.jump_indirect_sites:
    ins = g.site_inst(site.site_id)  # O(1) lookup of `@karyo.jump_indirect(tgt, insn_va, site_id)`
    if ins is None or not ins.is_karyo_indirect_br():
        continue
    tgt_val = ins.operands[0]  # property: operands[0]=target, [1]=insn_va, [2]=site_id
    if tgt_val.const_int is not None:  # property: constant integer or None
        targets[site.site_id] = [tgt_val.const_int]
    else:
        def_ins = g.def_of(tgt_val)  # method: trace SSA def without parsing text
        if def_ins is not None and def_ins.opcode == "select":
            vals = [op.const_int for op in def_ins.operands[1:] if op.const_int is not None]
            if vals:
                targets[site.site_id] = vals
if targets:
    dev = dev.resume(site_targets=targets, overlay=ov)

# 4. Trail of Bits CoBRA MBA Simplification (standalone expression OR lifted IR)
mba = karyo.cobra_simplify(
    "((x | 0x5C90) * (x & 0x5C90)) + (((x & 0x5C90) ^ 0x5C90) * (x & 0xA36F))",
    bitwidth=16,
    verify_smt=True,  # fail-closed: `verified` is True only when Bitwuzla/exhaustive proof succeeds (`spot_checked` tracks randomized full-width checks)
)
assert mba.simplified and mba.verified and mba.smt_proven and mba.spot_checked  # -> "23696 * x"
```

### Micro-Emulation, Composable VM Analysis & Concolic Devirtualization

```python
# 1. Inspect `.pdata` bounds, structured Zydis operands & wildcard byte signatures
pdatas = proj.pdata_entries  # [PDataEntry(start_va, end_va, unwind_va), ...]
print(proj.show_disassembly(0x140937BAA, max_insns=12, mode="linear"))
cmpxchg_vas = proj.find_pattern("F0 0F B1", section=".text")
memcpy_vas = proj.find_pattern("48 8B C1 4C 8D 15 ?? ?? ?? ?? 49 83 F8 0F", section=".text")
op0 = proj.disasm(cmpxchg_vas[0], max_insns=1)[0]["operands"][0]  # {"type": "mem", "base_reg": "rbx", "index_reg": "rbp", ...}

# 2. Single-pass <0.2s JIT Fast-Path auto-discovery via `watch_pcs` + `watch_write_ranges` / `watch_read_ranges`
emu = proj.emulate(
    0x140937BAA,
    regs={"rcx": proj.image_base},
    record_trace=False,       # skips per-insn UC_HOOK_CODE (uses cached UC_HOOK_BLOCK for insns_executed; when True, `emu.trace_truncated` flags >250k PC cap)
    map_teb_peb=True,
    stub_iat=True,
    cpuid={1: (0x306C4, 0x800, 0x4ED82203, 0x078BFBFD), (7, 0): (0, 0x27AB, 0, 0)},  # optional fixed `cpuid` by leaf or (leaf, subleaf); also accepted by `fn.emulate` & `verify_by_emulation`
    protect_ranges=[(text_va, text_size, "rwx")],  # optional VirtualProtect-style overrides (last-writer-wins on mapped pages; supports `"rwx"`, `"r-x"`, `"rw-"`, `"r--"`, `"---"` guard pages; keeps strict W^X when omitted)
    watch_pcs=cmpxchg_vas,    # captures full GPR snapshots (`emu.bp_hits`) at watched PCs without halting
    watch_write_ranges=[(data_va, data_size)],  # required: `emu.mem_writes` is empty unless ranges are supplied
    watch_read_ranges=[(data_va, data_size)],   # required: `emu.mem_reads` is empty unless ranges are supplied
    snapshot_ranges=[(data_va, data_size)],     # required: `emu.snapshots` is empty unless ranges are supplied
    max_write_events=30000,
    max_read_events=30000,
    capture_read_regs=False,  # set True to populate `regs` on each `MemReadEvent` (mirrors `capture_write_regs`)
    fast_forward=False,       # set True (with record_trace=False) to skip global UC_HOOK_BLOCK for maximum JIT speed
    break_on_pc_hits=[karyo.BreakpointHitSpec(target_va, stop_on_hit=5)],  # stop on Nth hit of target_va
    max_insns=50000,
)
# Read deobfuscated registers from `emu.bp_hits[0].regs`, write events from `emu.mem_writes`, and pre-read events (`addr`, `pc`, `size`, `value`, `step`, `regs`) from `emu.mem_reads`!

# 2b. Fast Trace Slicing & Perturbation (`capture_trace_snapshot` -> `trace_observe` / `lift_trace` / `concrete_oracle`)
# Use when a VM / crypto loop executes millions of instructions on fixed bytecode and static CFG devirtualization is overkill:
snap = proj.capture_trace_snapshot(
    entry_va,
    regs={"rcx": in_va, "rdx": out_va},
    break_on_pc_hits=[karyo.BreakpointHitSpec(round_header_va, stop_on_hit=1)],
    max_insns=20_000_000,
    stub_iat=True,
)
obs = proj.trace_observe(snap, karyo.TraceStopSpec(max_steps=5_000_000, stop_pcs=[round_end_va]), collect_builtins=True)
# Built-in `obs.shifts` (with `.src`), `obs.mul_clusters`, `obs.pc_hit_counts`, `obs.mem_summary`, plus optional
# `perturbations=[InjectSpec.reg(..., xor_delta=True, at_pc=...)]` for differential blinding/sensitivity checks.
res = proj.lift_trace(
    snap,
    injects=[
        karyo.InjectSpec.reg("x", "rax", bit_width=64),
        karyo.InjectSpec.mem("k", key_va, bit_width=64, at_step=inj_step),
    ],
    captures=[
        karyo.CaptureSpec.reg("out", "rdx", bit_width=64),
        karyo.CaptureSpec.reg_at_pc("mid_s0", pc0, "r10", min_step=cap_min),
    ],
    stop=karyo.TraceStopSpec(max_steps=5_000_000, stop_pcs=[round_end_va]),
    branch_policy="warn_and_freeze",  # or "freeze_concrete" | "assert_guard" | "stop_on_sym_branch"
    optimize_ir=True,
)
# `res.ir` is a straight-line `!karyo.trace_slice` LiftedIR (`res.ir.is_trace_slice == True`):
# compatible with `SmtEngine`, LLVM passes, `res.eval_concrete(args)`, `res.verify_against_oracle(...)`, and
# `res.ir.emit_coff(allow_preview=True)`, while production COFF/patching refuse it!
oracle = proj.concrete_oracle(snap)
oracle.advance_to(karyo.TraceStopSpec(max_steps=inj_step))  # advance once in RAM; `oracle.snapshot()` inspects checkpoint
outs = oracle.eval_batch(
    [[karyo.InjectSpec.reg("dx", "rax", concrete_value=1 << b, xor_delta=True)] for b in range(64)],
    [karyo.CaptureSpec.reg_at_pc("s0", pc0, "r10"), karyo.CaptureSpec.reg_at_pc("s1", pc1, "r15")],
    karyo.TraceStopSpec(max_steps=window_steps),
)  # 4KB COW dirty-page rollback reuses one snapshot & shared P-Code cache across all probes!

# 3. VPC-Sensitive Concolic Devirtualization (`explore_concolic` or shared-cache `explore_concolic_batch`)
with proj.experiment("concolic_devirt") as exp:
    ov = proj.overlay
    ov.add_mutable(data_va, emu.snapshots[data_va], label="vm_boot_data")
    ov.add_const(tbl_va, tbl_bytes, label="relocated_handler_table")
    # Range-level mutability helpers (note: PE LoadConfig `proj.security_cookie_va` and IAT are already Volatile by default):
    #   ov.mark_const(va, size) / ov.mark_mutable(va, size) / ov.mark_volatile(va, size)

    cfg = karyo.ConcolicConfig(
        entry_va=fn.va,
        initial_reg_policy="symbolic",  # or "zero" (non-arg GPRs default to symbolic `@karyo.intrinsic.entry_reg`)
        concrete_tsc=0x123456789,       # optional: every `rdtsc`/`rdtscp` returns this constant (`rdtscp` sets `ecx=0`)
        concrete_cpuid={1: (0x306C4, 0x800, 0x4ED82203, 0x078BFBFD), (7, 0): (0, 0x27AB, 0, 0)},  # optional fixed `cpuid` by leaf or (leaf, subleaf); exact subleaf wins, unmatched/symbolic stay symbolic
        fork_policy=karyo.ForkPolicy(
            fork_on_setcc=False,            # set True to fork on symbolic x86 `SETcc` instructions
            fork_two_val_loads=False,       # set True to fork on symbolic two-valued `CPUI_LOAD` addresses
            setcc_ranges=[],                # optional `[(start_va, end_va), ...]` scoping `fork_on_setcc`
        ),
        memory=karyo.ConcolicMemorySpec(
            writable_image="file",          # or "unknown" (treats non-Constant writable image sections as symbolic)
            symbolic_store_invalidates_writable=False,
            symbolic_store_invalidates_stack=True,  # narrows bounded/two-val stack writes & preserves atomic lowering on escaped stack RMWs; set False to keep concrete shadow propagation on dummy stores and local-stack xchg [rsp], reg
            arenas=[karyo.MemoryArena("vmctx", ctx_va - 0x100, 0x700, thread_private=True, assume_isolated=False)],  # function-local scratch copy (no writeback to `as(1)` on calls/`ret`); `thread_private=False` and `assume_isolated=False` (fail-closed on aliasing `as(1)`/calls) by default
        ),
        budgets=karyo.ConcolicBudgetSpec(
            max_nodes=25000,
            max_node_revisits=16,
            max_node_splits=64,
            max_concrete_loop_iters=2048,   # unrolls concrete init/relocation loops > 64 iterations cleanly (even outside dispatcher_ranges)
        ),
        indirect=karyo.ConcolicIndirectSpec(
            finite_domain=True,             # fast static FiniteDomain indirect-target expansion
            image_loads_in_walk=True,       # emit ValueGraph::kImageLoad for bounded constant-overlay loads during walking; set False to avoid in-walk LUT forking while keeping refinement active
            max_rounds=128,
            max_refine_blocks=16384,        # post-linear-coalesce CFG block cap for refinement/state recovery (0 = uncapped)
            use_smt=False,                  # opt-in Bitwuzla SMT indirect-target enumeration (smt_timeout_ms=1500, smt_max_blocks=128)
            recover_rsp_on_resume=True,     # fast-clone RSP recovery for pending sites on resume
            recover_regs=False,             # opt-in: also recover proven constant symbolic GPRs via `"karyo.regs"` on refine/resume (key-aware cycle filtering)
            refine_fold_luts=False,         # opt-in: run pre-GVN + post-GVN fold_luts on a fresh coalesced clone when fast clone leaves sites unresolved/unprobed
        ),
        post_opt=karyo.ConcolicPostOptSpec(
            level="full",                   # "full" (default) | "minimal" (arena/stack lowering + single caller pipeline, ideal for fast intermediate resume rounds) | "regs_only" | "none"
            pipeline="",                    # customizes Round 3 LLVM pipeline when level="full", or the single pipeline when level="minimal"
            run_cobra_mba=False,
            fold_luts_before_gvn=False,     # opt-in (when level="full"): defer instcombine until after arena unanchoring + stack forwarding + pre-GVN fold_luts, then fold once more after scalar Round-3 O3 (avoids PHI-load sinking & GVN PRE `phi ptr`)
            attach_dynamic_arena_accesses=True,  # re-home dynamic arena-derived addrspace(1) accesses onto arena allocas in post-opt
            keep_site_bundles=False,        # opt-in: keep `"karyo.ret"`/`"karyo.rsp"`/`"karyo.regs"` bundles on open sites for caller-optimized `resume(resume_ir=...)` (strip later via `ir.strip_site_bundles()` / `passes.StripSiteBundles`)
        ),
        node_key=karyo.NodeKeySpec(
            vpc_expr=karyo.StateExpr.mem(ctx_va + vip_off, 8),  # or `StateExpr.reg_mem("rbp", 0x10, 8)` / `hash_regs_in_ranges=[(vm_lo, vm_hi)]`
            track_rsp_in_ranges=[(vm_lo, vm_hi)],
            key_exprs=[karyo.StateExpr.mem(ctx_va + rkey_off, 4)],
            dispatcher_ranges=[(a - 0x500, a + 0xC00) for a in cmpxchg_vas],
            dispatcher_stack_value_ranges=[(vm_lo, text_end), (0x80000, text_end - proj.image_base)],
            # Optional `custom_key_fn(state, next_addr, default_ctx) -> int` receives `state.pc` (next_addr) and `state.from_va` (predecessor block VA, or indirect site VA on switch case transfers).
        ),
        call_boundary=karyo.CallBoundarySpec(
            entry_end_va=fn_end_va,
            internal_ranges=[(vm_lo, vm_hi)],   # most-specific range wins over external_ranges
            external_ranges=[(vm_hi, text_end)],
            auto_inline_max_insns=0,            # set e.g. 16 to auto-inline small leaf helper gadgets in external_ranges
            noop_vas=[chkstk_va],
            noreturn_vas=[],  # `int 29h` (__fastfail) is modeled as noreturn `@karyo.intrinsic.fastfail` automatically
            defer_vas=[],     # pause exploration at these target VAs as open `@karyo.jump_indirect` (`target_kind="deferred"`), skipped by `finite_domain`/`use_smt` until resumed
            callee_effects=proj.iat_callee_effects(arities={"VirtualAlloc": 4}),  # builds `__karyo_iat_<Name>` CallEffects for every IAT stub VA (`imp["stub_va"]`) + `jmp [iat]` thunk so `patch_binary` links cleanly
            auto_noop_security_cookie=False,       # opt-in (default False for soundness): treat PE Load Config __security_check_cookie as NoopHelper
            speculative_indirect_tail_calls=False, # opt-in (default False for soundness): promote non-call indirect jumps with return address on stack to indirect tail-calls (stack-arg inference bounded by enclosing function's incoming stack args)
            max_inferred_call_arity=0,             # 0 = default cap 32; non-zero (e.g. 4) caps inferred external/indirect arity without affecting explicit `CallEffect.arity >= 0` or x86 `stdcall_pop_bytes` (stack-arg inference ignores `Opaque` clobber windows, and inferred Win64 calls <= 4 args trim trailing untouched `CallClobberReg` / post-`num_args` `EntryReg` registers)
            site_effects={},  # `{insn_va: CallEffect(...)}` for indirect `call` or indirect `jmp` tail-call sites (empty `symbol_name` keeps dynamic indirect `call %ptr(...)` with explicit arity/ABI; non-empty emits a named call and auto-applies `win32_abi_db` arity/stdcall_pop/noreturn when `arity=-1`)
            # `custom_call_fn(state, target_va)` (with `state.pc` for call-site VA, `target_va == 0` for indirect calls; maps to C++ `custom_call_effect_fn`)
            # and `callee_effects` (`VA -> CallEffect | (name, arity[, pop])`; `entry_va` and `custom_symbols` removed)
            # may return `(name, arity)`, `(name, arity, pop)`, or `karyo.CallEffect(symbol_name, arity,
            # calling_conv="cdecl"|"stdcall"|"thiscall"|"fastcall", ret_bits=0|32|64, stdcall_pop_bytes=...,
            # is_noreturn=..., is_variadic=..., clobber_writable_image=..., clobber_constant_memory=..., clobber_ranges=[...], preserved_regs=[...])`;
            # custom symbol addresses are recorded in `!karyo.extern_syms` so `patch_binary` resolves them automatically.
        ),
    )
    dev = fn.explore_concolic(config=cfg, overlay=ov)
    # Inspect structured exploration diagnostics if exploration stops early:
    #   dev.places, dev.edges, dev.unresolved_sites, dev.jump_indirect_sites (`insn_va`, `block_va`, `xfer_kind`, `target_kind`, `two_vals`, `target_expr_preview`),
    #   dev.ret_sites, dev.unknown_apis, dev.resolved_indirect, dev.first_vip_lost_va, dev.first_rsp_lost_va, dev.fastfails
    # Incrementally resume the single-shot `ConcolicSession` without re-exploring prefix nodes (`dev.session.consumed` tracks single-shot use;
    # `resume_from` was removed from `ConcolicConfig` / `explore_concolic`):
    #   dev = dev.resume(resume_ir=cleaned_ir)
    #   dev = dev.session.resume(site_targets={site.site_id: [0x140001010]}, prune_dead_sites=dead_sids, probe_resume_ir_state=True, overlay=ov)  # pass probe_resume_ir_state=False on cycle-closing rounds to skip IR constant-state probing
    # Or across N functions sharing the decoded SLEIGH P-Code cache:
    # batch_results = proj.explore_concolic_batch(configs_list, overlay=ov)
    ok, err = dev.ir.verify()
    assert ok, err
    fn.replace_ir(dev.ir)
    exp.commit(f"Devirtualized {hex(fn.va)} ({dev.unique_vstates} vstates -> {dev.ir.metrics.block_count} blocks)")
```

#### Concolic Exploration Gotchas & Best Practices (Read Before Multi-Round VM Loops)

1. **`resume_ir` (Per-`!karyo.site`, Closed) vs. `force_succ` (Global `insn_va`, Open) — Critical Distinction:**
   - **Prefer `dev.resume(resume_ir=cleaned_ir)` for VM dispatchers and shared handler jumps:** Every unresolved `@karyo.jump_indirect(i64 %tgt, i64 <insn_va>, i64 <site_id>)` emitted by `ConcolicExplorer` carries `!karyo.site !{!"<block_name>"}` metadata identifying its exact `NodeKey = (addr, vpc, rsp, state_hash)` basic block and terminates with `call @llvm.trap(); unreachable`. Each `JumpIndirectSiteInfo` exposes `insn_va` (the terminating instruction's native VA), `block_va` (the `NodeKey` entry VA), and `xfer_kind` (`"jmp" | "call" | "ret" | "tail_call"`). When you pass `resume_ir=cleaned_ir`, Karyo matches each site by `!karyo.site` (and recovers constant `RSP` / opt-in GPRs / local-stack key slots on pending sites when `probe_resume_ir_state=True`, guarded against cycle-ancestor conflicts using pre-recovery `state_snapshot`; pass `probe_resume_ir_state=False` to opt out of all IR state-recovery probing on cycle-closing rounds while still harvesting targets and applying `site_targets`/`prune_dead_sites`) and expands **only that specific `NodeKey`** directly on the live pure-P-Code walk graph into a closed edge (`1` target $\rightarrow$ direct `br`; $\ge 2$ targets $\rightarrow$ closed `switch` with its `.swdef` default terminating in `@llvm.trap(); unreachable`). Note that on Win64 (`x86_64`), when `ConcolicConfig.num_args < 4` and `symbolic_regs` is empty, the emitted entry function signature is trimmed to exactly `num_args` parameters (`rcx`, `rdx`, `r8`, `r9` prefix).
   - **What `resume_ir`'s C++ harvester accepts:** `collect_finite_targets` extracts targets from `ConstantInt`, `select` trees, `phi`s, single-bit `and`, `zext`/`sext`/`trunc`, and binary ops where *at least one* operand is single-valued. If your custom Python pass resolves a correlated multi-leaf arithmetic cone to concrete targets `[t0, t1, ...]`, rewrite `arg0` of that `@karyo.jump_indirect` in `cleaned_ir` to `i64 t0` (or a nested `select` tree over `t0, t1, ...`) **while keeping its `!karyo.site !N` metadata intact**, and pass `resume_ir=cleaned_ir` (avoid running `simplifycfg` tail-merging across distinct `!karyo.site` calls beforehand so `!karyo.site` is not dropped).
   - **Avoid `CallBoundarySpec.force_succ[insn_va]` on shared VM handler gadgets:** `force_succ` is matched against the terminating transfer instruction's `insn_va` (not block-start `block_va`, ignoring `vpc`, `rsp`, and `state_hash`) and keeps an open `.fswdef` fallback block alive. In VMs that reuse handler epilogue `jmp reg` instructions across different virtual states, accumulating targets in `force_succ[insn_va]` retroactively cross-wires every earlier visit's state into every later visit's targets, causing exponential CFG/switch bloat; however, active `force_succ` entries only take Plan 0 for those specific forced sites and do not blind `resume_ir` resolution on unforced sites. Use `force_succ` **only** when `insn_va` is a dedicated, single-context native transfer site.
2. **Interpreting `dev.vm_exits` and `dev.ret_sites`:**
   - `vm_exits` is derived in `build_report()` from live reachable function exits (`ReturnInst`s reached via `CPUI_RETURN` popping `ConcolicOptions.sentinel_va` = `0x500000FFFF` at `[stack_top]` = `[0x500000100000]`, via `force_succ` / `resume(site_targets={sid: [sentinel_va]})` reaching `sentinel_va`, or via post-opt folding of an indirect exit target to `sentinel_va`), reconciled 1:1 with `dev.ret_sites` (`ConcolicRetSite`) and open `dev.jump_indirect_sites`.
   - Unknown/symbolic `[RSP]` returns (`CPUI_RETURN`) fail closed instead of fabricating exits: they emit `@karyo.jump_indirect(i64 %ret_val, i64 <ret_insn_va>, i64 <site_id>)` with `xfer_kind == "ret"` alongside a diagnostic `ConcolicRetSite(outcome="symbolic_indirect")` without incrementing `vm_exits`. Resolving such a site to `[sentinel_va]` via `resume(...)` promotes it to `vm_exits` and reconciles `ret_sites` and x86 stdcall pop inference (`stack_top_delta`). If `dev.vm_exits == 0` after reaching a `VMEXIT` stub, inspect remaining `jump_indirect_sites` and `ret_sites` (common causes: an inlined callee missing from `custom_call_fn`, mismatched frame adjustment leaving `RSP != stack_top`, or an encrypted return address on the stack).
3. **Pass Budgeting on Large Multi-Round Modules & Offline `.zst` Iteration:**
   - Do **not** run heavy SMT passes (`cobra_mba`, `smt_opaque_pred`, `smt_indirect_br`) uncapped inside every intermediate `res.resume()` round once IR grows past a few thousand lines—use bounded `<key=val>` parameters (e.g. `cobra_mba<total_timeout_ms=5000;max_exprs=200>`, `smt_opaque_pred<timeout_ms=500>`) or run fast algebraic/scalar passes (`scalarizer`, `sroa`, `early-cse`, `gvn`, `instcombine<max-iterations=4>`, `cleanup_split_phis`, `partial_reg_cleanup`, `mba_simplify`, `branch_cond_prop`, `finite_set_prop`, `strip_dead_timing`) inside the discovery loop, and run `cobra_mba` / SMT cone passes once after CFG convergence.
   - Workspace snapshots live in `<workspace>.karyo/objects/*.zst` (zstd-compressed LLVM bitcode). When debugging a custom pass on round $N$, test it directly in `<1s` against the saved `.zst` bitcode (`karyo.module_from_bitcode` or `llvm-dis-19` / `opt-19 -passes=verify`) instead of re-running rounds $0 \dots N-1$.
4. **High-Impact Exploration Hygiene (`hash_regs_in_ranges`, `iat_callee_effects`, `defer_vas`, & `mark_volatile`):**
   - **Never include `.rdata`/`.data` in `NodeKeySpec.hash_regs_in_ranges`:** Restrict `hash_regs_in_ranges` strictly to executable VM/dispatcher code ranges (and the stack range if needed). Hashing data-section pointers causes loop cursors and string pointers to fragment `NodeKey` state into thousands of redundant nodes.
   - **Prefer C++ `callee_effects` over Python `custom_call_fn`:** Seed `callee_effects=proj.iat_callee_effects(...)` (backed by Karyo's generated ~33k-entry Win32/WDK/NTDLL/CRT ABI database queryable via `karyo.lookup_win32_api(name)`, covering both PE IAT synthetic `stub_va`s and `jmp [iat_slot]` thunks with `__karyo_iat_<Name>` symbols so `patch_binary` links cleanly to the PE IAT) plus any static native helpers, keeping `custom_call_fn` only for truly state-dependent decisions to avoid per-transfer Python GIL overhead. When an imported custom/ordinal DLL export has an incomplete or missing ABI in `win32_abi_db`, both `proj.iat_callee_effects(...)` and `proj.explore_concolic(...)` (even when seeded with unresolved entries from `proj.iat_callee_effects()`) emit a `UserWarning` and populate `dev.unknown_apis` with exact `CallBoundarySpec(callee_effects={...})` override instructions (including `stdcall_pop_bytes`/`calling_conv` on x86-32, or `arities={...}` on x86-64).
   - **Use `CallBoundarySpec.defer_vas` for staged/recursive exploration:** Add target VAs to `defer_vas` to pause exploration cleanly at those entries (`target_kind == "deferred"`) without inlining, synthesizing an external call, or auto-expanding in `finite_domain` / `use_smt`; resume a single site later with `dev.resume(site_targets={site.site_id: [va]})` or un-defer globally by removing `va` from `defer_vas` on `dev.resume(config=cfg)`.
   - **Mark dumped runtime globals volatile:** When seeding a runtime memory dump of `.data`/`.bss` into `OverlayMap`, call `ov.mark_volatile(va, size)` on runtime-mutable flags/globals (e.g. lazy-init booleans, heap pointers) so `OverlayFold` never bakes one dump's snapshot value as an eternal constant.

```python
# 4. Verify via relocated-PE emulation (checks `rax`/`eax`, `rsp`/`esp`, callee-saved regs/DF, auto-marshaled buffer payloads, `compare_regs`, and `compare_mem`; works on both PE-backed and `from_raw_code` projects)
emu_eq = fn.verify_by_emulation(inputs=[karyo.InputCase(args=[b"hello\x00"], compare_regs=["edx"])], overlay=ov, max_insns=250000)
assert emu_eq.passed, emu_eq.to_dict()

proj.patch_binary("sample_devirt.exe", [fn], wipe_ranges=[(vm_lo, vm_hi - vm_lo)])
```

### Compiling & Patching Deobfuscated Functions Back into PE Executables

```python
# Emit standalone Windows COFF (.obj)
coff_bytes = fn.compile_coff("out/sub_140001000.obj")

# Or emit a non-mutating decompiler-preview COFF (.obj) for partial IR with open `@karyo.jump_indirect` /
# `@karyo.intrinsic.unexplored` / `@karyo.intrinsic.clobber_reg.*` sites (stubs open sites to
# `__karyo_open_site_<sid>_<va_hex>` on a clone; production `emit_coff()` and `patch_binary()` still reject
# raw open sites and any IR tainted with `!karyo.preview_stubbed`):
preview_coff = ir.emit_coff("out/sub_140001000_preview.obj", allow_preview=True)
# preview_coff = fn.compile_coff("out/sub_140001000_preview.obj", allow_preview=True)

# Or recompile, link into a new `.karyo` section, resolve COFF relocations
# (`__karyo_va_*` / `__karyo_iat_*` / `!karyo.extern_syms`), emit `.reloc` base relocations, and detour-patch:
# Note: Bind custom/in-memory `LiftedIR` via `fn.replace_ir(ir)` inside an experiment before patching `[fn]`.
# `patch_binary` overwrites `fn.va` with a `jmp` detour into `.karyo` (`report.karyo_section_va`); external
# decompilers (e.g. IDA/Hex-Rays) inspecting `fn.va` will see a 1-line thunk jumping to the `.karyo` body.
report = proj.patch_binary("sample_deobf.exe", functions=[fn])
print(report.to_dict())

# For internal/obfuscated functions with non-standard register calling conventions
# (`patch_binary` and `verify_by_emulation` fail closed if `use_raw_state_shim` mismatches `karyo.raw_state_abi`,
# and `import_rewrites` preserves `FF 15` indirect calls via Zydis decoding):
with proj.experiment("custom_abi_fn") as exp:
    fn_custom.lift(raw_state_abi=True, opt_pipeline=passes.DEOBF_STANDARD_PIPELINE)
    exp.commit("Lifted with raw GPR state ABI")
proj.patch_binary("sample_deobf.exe", functions=[fn_custom], use_raw_state_shim=True)
```

## 3. Built-in LLVM & Karyo Passes (`karyo.passes`)
- `passes.OverlayFold` (`"overlay_fold<trust_const=0|1>"` / `ir.fold_overlay(overlay, *, trust_const=False)`): Folds `addrspace(1)` target-memory loads from constant `OverlayMap` addresses, scalar `select`s over two constant target addresses, and mixed 1-constant/1-non-constant `select` pointers (using an in-place `addrspace(0)` alloca load + `select` for provably in-bounds lifetime-free static entry allocas, or a guarded 1-arm diamond CFG split so non-constant pointers are never speculatively loaded) into `ConstantInt`/`ConstantFP`, `SelectInst`, or diamond `PHINode` values. Pass `trust_const=True` (or `passes.OverlayFold(trust_const=True)`) to fold past preceding dynamic `addrspace(1)` writes and unmarked calls when `Constant` overlay regions are known immutable (still fails closed on overlapping static-VA stores, `atomicrmw`, `cmpxchg`, and constant-length `MemIntrinsic` writes).
- `passes.StackPromote` (`"stack_promote"`): Promotes constant-offset `RSP`/`ESP` (`karyo_stack`) accesses (including `and esp/rsp, -align` aligned-frame prologues) from `addrspace(1)` to `addrspace(0)` GEPs so `SROA` + `mem2reg` lift stack spills and `push`/`pop` junk into SSA registers.
- `ir.promote_memory_arena(base_va, size, name="karyo_arena", zero_init=False, assume_isolated=False)`: Promotes arbitrary `[base_va, base_va + size)` memory arenas (`%vmctx`, `%karyo_cstack`) into `addrspace(0)` allocas so `SROA` scalarizes virtual registers and stack slots; fails closed on unpromoted aliasing `addrspace(1)` accesses unless `assume_isolated=True` (legacy `promote_vm_context` removed).
- `passes.CleanupSplitPhis` (`"cleanup_split_phis"` / `ir.cleanup_split_phis()`): Collapses split 32/64-bit masked PHIs & Selects after `SROA`, closed PHI/Select cycles across all integer widths and pointer types, and correlated 2-predecessor loop-header `select`/`zext i1`/`add(select, K)` backedge PHI groups into one shared `i1` PHI plus header `select`s.
- `passes.ForwardAllocaLoads` (`"forward_alloca_loads"`): Sound escape-aware cross-block monotonic loop-fixpoint byte-granular store-to-load forwarding for static allocas (including provenance-narrowed `addrspace(1)` clobbering of escaped allocas, on-demand prior-load hoisting before `select ptr` stores for live lifetime-free static allocas with subsequent in-block consumers, `undef`/poison-safe `select`-store and `select`-load forwarding, overlapping/misaligned stores, and large allocas where LLVM GVN hits `memdep-block-scan-limit`), plus intra-block same-symbolic-base `addrspace(1)` store-to-load forwarding and poison-safe load-to-load CSE (supporting `X + C` and `(X & -A) + C` with wrap bounds and fail-closed cross-base/call/volatile/atomic invalidation).
- `passes.DeadAllocaStores` (`"dead_alloca_stores"`): Sound single-pass post-order byte-granular dead store elimination for static allocas (including escaped `%karyo_cstack_frame` allocas via `ptr_may_alias_escaped_alloca` and provenance-narrowed `addrspace(1)` read intervals).
- `passes.DeadAlloca` (`"dead_alloca"`): Sound backward-reachability + `PostDominatorTree` control-dependence elimination for non-escaping static allocas stuck in closed dynamic-GEP RMW cycles (e.g., dead obfuscator chaff arrays).
- `passes.LocalizeStackFrame` (`"localize_stack_frame"` / `ir.localize_stack_frame()`): Rewrites surviving typed `ptr inttoptr` synthetic concolic stack pointers recorded in persistent `!karyo.local_frame` metadata and `derives_from_frame` `addrspace(1)`/`addrspace(0)` accesses onto the live `%karyo_cstack_frame` / local `addrspace(0)` frame alloca, and also performs metadata-free provenance localization across all additional `ptrtoint`/`addrspacecast`-escaped static entry allocas (supporting stripped metadata and multiple inlined stack frames while leaving out-of-bounds offsets, plain integer constants, and `@karyo.intrinsic.clobber_range` barriers untouched; also invoked automatically before COFF emission).
- `passes.CompactStackFrame` (`"compact_stack_frame"` / `ir.compact_stack_frame()`): Standalone stack-arena compaction pass (shared with `ConcolicPostOptimizer`) that shrinks `%karyo_cstack` / `%karyo_cstack_frame` (or the alloca named in `!karyo.local_frame`) down to its minimal aligned escaped slice `%karyo_cstack_frame` while splitting private slots into `%karyo_cstack_priv` for scalarization, updating `!karyo.local_frame` bounds/names, and failing closed on unbounded escapes, volatile/atomic unsafe accesses, or clobbered `SelfStore` reloads.
- `passes.ScalarizeAllocas` (`"scalarize_allocas<max_bytes=N;assume_isolated_slots=0|1>"`): Splits wide `i128`/`<2 x i64>` accesses on overlapping `addrspace(0)` allocas (`ir.split_overlapping_allocas()`), lowers non-volatile/non-atomic 2-arm constant-offset `select ptr` loads and provenance-free/byte-exact integer stores (freezing potentially-`undef` conditions once and honoring escape/isolation rules for speculative arms), extracts disjoint non-aliasing constant-offset clusters (preserving bounded `select`s, bounded dynamic GEPs including non-sign-wrapped negative-min downward GEPs clamped to `[0, hi_excl)`, and `clobber_range`s) into unescaped scalar or byte-array slices so `mem2reg`/`SROA` promote them cleanly, and lowers small non-escaping aggregate allocas (`<= max_bytes`, default `128`) into per-byte `i8` allocas. In default sound mode (`assume_isolated_slots=False`), allocas retained by a pure null-check or non-escaping/non-aliasing `ptrtoint` are split soundly while failing closed on any address-bit exposure, call/memory escape, or aliasing access. Pass `passes.ScalarizeAllocas(assume_isolated_slots=True)` (`"scalarize_allocas<assume_isolated_slots=1>"`) when analyzing a `ptrtoint`-escaped frame (e.g., `%karyo_cstack` whose integer base is passed to external calls) whose non-blocked constant-offset local slots are known not to be aliased through `ptrtoint` (direct pointer escapes and blocked intervals remain strictly enforced).
- `passes.PruneDeadClobberRanges` (`"prune_dead_clobber_ranges"`): Erases `@karyo.intrinsic.clobber_range` barriers on non-escaping static allocas when no load overlaps the barrier range.
- `passes.PruneCoveredSwitches` (`"prune_covered_switches"` / `ir.prune_covered_switches()`): Prunes unreachable default edges from all provably covered switches.
- `passes.CanonicalizeConstantCalls` (`"canonicalize_constant_calls"` / `ir.canonicalize_constant_calls()`): Rewrites constant-folded `call inttoptr (<VA> to ptr)` calls into named `@sub_<va>` calls and records them in `!karyo.extern_syms`.
- `passes.StripDeadTiming` (`"strip_dead_timing"` / `ir.strip_dead_timing()`): Explicit opt-in pass that erases unused `@karyo.x86.rdtsc`, `@karyo.x86.rdtscp`, and `@karyo.x86.cpuid` calls (including dead `extractvalue` projections) while preserving all live timing/CPUID calls intact so LLVM GVN never CSEs distinct timestamps.
- `passes.StripSiteBundles` (`"strip_site_bundles"` / `ir.strip_site_bundles()`): Strips internal `"karyo.ret"`, `"karyo.rsp"`, and `"karyo.regs"` operand bundles from call instructions after caller-side `ConcolicPostOptSpec(keep_site_bundles=True)` optimization rounds (also applied automatically before COFF emission).
- `passes.StubOpenSitesForPreview` (`"stub_open_sites_for_preview<zero_clobber_regs=0|1>"` / `ir.stub_open_sites_for_preview(*, zero_clobber_regs=False)`): Opt-in preview pass replacing live `@karyo.jump_indirect` calls with `dso_local` `@__karyo_open_site_<sid>_<va_hex>(tgt)` calls + `ret`, `@karyo.intrinsic.unexplored` calls with `@__karyo_unexplored_<idx>()` + `ret`, and (when `zero_clobber_regs=True`) zeroing `@karyo.intrinsic.clobber_reg.*` calls while preserving strict rejection of `EntryReg`, `X86SysInsn`, `X86Userop`, `FastFail`, and `CallIndirect`. Attaches module-level `!karyo.preview_stubbed` metadata (propagated across `ir.link(...)` and `ir.extract_region(...)`) so production `ir.emit_coff()` (`allow_preview=False`), `proj.patch_binary(...)`, and `fn.verify_by_emulation(...)` refuse preview-stubbed IR. Prefer `ir.emit_coff(out_path, allow_preview=True)` / `fn.compile_coff(out_path, allow_preview=True)` to emit preview COFFs non-destructively without mutating or tainting `ir`.
- `passes.ProveLoopInvariants` (`"prove_loop_invariants<max_loop_blocks=N;max_iters=N>"` / `ir.prove_loop_invariants(pipeline="", *, overlay=None, max_loop_blocks=16, max_iters=8)`): Greatest-fixpoint Hoare inductive loop-invariant prover over natural single-entry loops (<= `max_loop_blocks`). Proves mutually-dependent circular constant invariants, conditional-backedge-guarded invariants, overlay-backed invariants, and dominating provably-defined non-constant invariants (`ptrtoint %karyo_cstack`, `noundef` args, globals) via isolated single-iteration region probes (reusing `extract_region`, supporting custom `pipeline` strings/`PassSpec`s and loaded LLVM pass plugins), failing closed on irreducible loops, un-frozen potentially-`undef`/`poison` values, clobbered overlays, or non-convergent `max_iters` budgets.
- `ir.extract_region(blocks, *, entry_block="", capture_live_outs=True)`: Read-only native LLVM IR single-entry region slicer returning a workspace-detached `LiftedIR` in an independent `LLVMContext`. Promotes external live-ins to conservative parameters (zero optimistic attributes), synthesizes multi-preheader entry trampolines, remaps intrinsics/globals/callees, optionally anchors live-outs and return values so `-O2`/`-O3` preserves region outputs, and propagates `!karyo.va`, matching `!karyo.extern_syms`, `!karyo.image_bounds`, and `!karyo.preview_stubbed` taint.
- `passes.PartialRegCleanup` (`"partial_reg_cleanup"`): Simplifies redundant `AL`/`AX`/`EAX` partial-register bitmasks.
- `ir.find_dispatchers()` & `passes.PathSpecialize` (`"path_specialize<max_hops=N;max_iters=N>"` / `ir.specialize_paths(target_blocks=..., state_phis=..., max_hops=24, max_iters=64)`): Composable CFF inspection & path-specialization primitives. `find_dispatchers()` returns `DispatcherInfo` hubs (`block_name`, `pred_count`, `succ_count`, `resolvable_preds`, `has_switch`, `state_phis`), and `specialize_paths()` evaluates bounded arithmetic/`select` trees and clones upstream merge blocks to wire predecessors directly to target blocks while preserving SSA dominance.
- `passes.MBASimplify` (`"mba_simplify"` / `ir.simplify_mba()`): CFG-preserving algebraic peepholes collapsing linear, disjoint-OR/XOR, odd-affine modular-inverse, odd-multiplier affine loop IV un-encoding, same-block PHI-pair additive cancellation (unconditional and inductive loop-invariant pairs), two-sided sign-bit range-check folds, contiguous bit-slice reassembly, narrowed widened multiplies (`trunc (mul (zext/sext x), C)`), 2-limb split constant multiplies (including `shl`+`or` with `KnownBits` bounds), positive-shift zero-predicate reductions (`icmp eq/ne (lshr ... x, ...), x` -> `x ==/!= 0`), consecutive-product parity (`(x * ~x) & 1`, `(x * (x ± 1)) & 1`), boolean-lerp, multi-use/inverted-condition `select`-linear pairs, and two's-complement masked Mixed Boolean-Arithmetic identities that stock LLVM `-O2`/`-O3` miss.
- `passes.BranchCondProp` (`"branch_cond_prop"` / `ir.propagate_branch_conditions()`): Lowers `switch` on pure `select` trees (or `zext`/`sext` of `i1`) with constant leaves into `br i1` decision trees, exhaustively inverts pure single-leaf narrow-domain `icmp eq/ne` compares (`zext`/`sext` `i1..i8` or constant-mask `and` with popcount `1..8`, domain `2..256`), simplifies boolean-cone branches and `trunc iN to i1` expressions (including canonical minimal 2–4-leaf minterm/maxterm synthesis), lowers `addrspace(0)` conditional stores through `select` pointers targeting dead in-bounds unescaped local alloca slices into guarded branches (`if (cond) store V, real_ptr`, with `freeze` on potentially-`undef` conditions) or erases both-dead stores, sinks pure single-successor chains, propagates dominating `{0, 1}`/equality conditions across integer ops, non-integer `SelectInst` operands (including pointers), truth-table-entailed downstream `icmp`/`trunc`s, conditional-branch PHI incoming edges, and acyclic `phi i1` loop-exit dominator subtrees (via `Back`-edge entailment), and folds correlated boolean/logical-`select`/widened-`zext`/`select`-arm ops (including `(x == C) && (f(x) == f(C))` / `(x != C) || (f(x) != f(C))` collapse, depth-bounded `<= 3` flag-free partial `SelectInst` arm folding, sibling constant-arm `SelectInst`s, 1-arm diamond `PHINode`s, and scalar integer intrinsics) with strict poison/`freeze`/`undef` safety.
- `passes.FlagCompareFold` (`"flag_compare_fold"` / `ir.fold_flag_compares()`): CFG-preserving fold of the lifted `SF xor OF` signed-condition idiom (an `i1` xor or `icmp eq/ne i1` of a sign test and an overflow bit) back into one `icmp slt`/`sge`, proven per site: predicates of one value with constant offsets are decided exactly over their change points (poison-aware, via the shared IR evaluator), and `sign(a - b) xor ssub.ov(a, b)` is `a <s b`. Runs by default in concolic post-opt Round 3, after `default<O3>` (before it, O3 makes selects of the simplified branches), so `branch_cond_prop` and `finite_set_prop` there, and any later pipeline (jump threading, SCCP, `path_specialize`), see flattened dispatchers' signed compare trees as plain compares.
- `passes.FoldLuts` (`"fold_luts<max_combos=N;trust_const=0|1>"` / `ir.fold_luts(overlay=None, max_combos=65536, *, trust_const=False)`): Radix-agnostic, CFG-preserving LLVM LUT synthesis & multi-digit fusion pass (backed by the verified `karyo::lut` synthesizer). Pass `trust_const=True` (or `passes.FoldLuts(trust_const=True)`) to fold past preceding dynamic `addrspace(1)` writes and unmarked calls while still blocking on overlapping static-VA stores, `atomicrmw`, `cmpxchg`, and constant-length `MemIntrinsic` writes. Synthesizes provably-bounded 0–4 input single-load, compositional multi-load, and `ICmp`-rooted `Constant` `OverlayMap` table cones (all 16 2-input bitwise ops, 1D–4D affine/masked-affine including unaligned base-offset narrow affine, product, carry/borrow, full-adder/subtractor, 1D piecewise-constant step functions, Shannon decomposition, 3-input per-bit XOR Boolean, Myhill-Nerode permuted state-chain quotients, `icmp`/small `select` trees, through bit-inversions, `sext`/`ashr`, and `fshl`/`fshr`, with three-tier hierarchical cutting `Shallow` → `ThroughUnfoldedLoads` → `Deep` over `SelectInst`/multi-operand `Add`/`Sub`/range/`i1`/unfolded-table slice-domain leaves) and collapses mixed-width 1–3 input bit-parallel Boolean trees, multi-digit (`2`/`4`/`8`/`16`-bit) reassembled carry-ripple `add` / borrow-ripple `sub` chains, disjoint-slice zero/all-ones reductions, and multi-digit equality chains into single wide scalar operations.
  - **Pass ordering matters for LUT-heavy IR (run `FoldLuts` *before* `InstCombine` / `GVN` / `O3`):** Running `InstCombine` first sinks diamond/switch table loads across PHIs into `phi ptr addrspace(1)`/`phi i64 -> inttoptr`, and `GVN` PRE hoists constant-table loads into `phi ptr addrspace(1)`—both of which obscure table cones from `FoldLuts`. (`LiftedModule::run_passes` already keeps `default<O*>` scalar by disabling SLP/loop vectorization and loop interleaving.) Use either:
    1. `ConcolicPostOptSpec(level="full", fold_luts_before_gvn=True)` — defers `instcombine` (using `instsimplify` in Round 1) until after arena unanchoring, stack forwarding, dead-store elimination, and the pre-GVN `fold_luts` loop, then runs a final `fold_luts,adce` pass after scalar Round-3 `default<O3>`, or
    2. `ConcolicPostOptSpec(level="regs_only")` followed by `ir.run_passes(passes.DEOBF_LUT_PIPELINE, overlay=ov)` (or an explicit `ir.fold_luts(overlay=ov)` fixpoint loop interleaved with `EarlyCSE, DSE, ADCE, SimplifyCFG, OverlayFold` before running `GVN`, `InstCombine`, `O3`, and optionally `SmtOpaquePred` / `SmtBranchCmp`).
- `passes.FiniteSetProp` (`"finite_set_prop"` / `ir.propagate_finite_sets()`): CFG-preserving product-lattice propagation combining bounded finite sets (<= 8 constants) with unbounded-depth monotone `KnownBits` and exact poison-flag proofs across PHIs, selects, freezes, casts, arithmetic, and comparisons—folding multi-constant and bit-level invariants past LLVM's depth-6 limit and soundly eliminating provably non-poison `freeze` instructions.
- `passes.CoBRAMBA` (`"cobra_mba<verify_smt=0|1;max_vars=N;min_ast_size=N;total_timeout_ms=N;max_exprs=N>"`): Runs Trail of Bits' 36-pass **CoBRA** MBA engine across lifted LLVM IR (handling linear, semilinear/constant-masked, polynomial, mixed-product, and narrowed `trunc` MBAs) with per-expression Bitwuzla `QF_BV` / exhaustive / full-width equivalence verification (included automatically in `DEOBF_SMT_PIPELINE`, or callable via `ir.cobra_simplify(verify_smt=True, max_vars=16, min_ast_size=3, total_timeout_ms=0, max_exprs=0)`; legacy `"cobra-simplify"` pass alias removed).
- `passes.SmtOpaquePred` (`"smt_opaque_pred<timeout_ms=N>"`): Queries Bitwuzla under exact path reachability constraints (including exact path-conditioned acyclic merge PHIs) to fold provably constant (`AlwaysTrue` / `AlwaysFalse`) branches into unconditional jumps.
- `passes.SmtBranchCmp` (`"smt_branch_cmp<timeout_ms=N>"` / `ir.recover_branch_comparisons(overlay=None, timeout_ms=1000)`): Simplifies 2-case `unreachable`-default switches to conditional branches and uses Bitwuzla Cone-of-Influence proofs (including exact path-conditioned acyclic diamond/short-circuit merge PHIs, counterexample filtering, compound-operand and compound-threshold stand-ins, 1-boundary threshold and 2-boundary modular range-check `(a - t0) ult/uge (t1 - t0)` synthesis, and non-branch `i1` predicate recovery feeding `select`/`zext`/`sext`/`ret` outside `freeze` cones under strict Alive2 `undef`/`freeze` soundness) to rewrite complex obfuscated conditions into a single proven-equivalent `icmp` (or 2-inst modular range check).
- `passes.SmtIndirectBr` (`"smt_indirect_br<max_targets=N;timeout_ms=N>"`): Enumerates feasible `@karyo.jump_indirect` targets via Bitwuzla + `OverlayMap` and rewrites resolved jumps into LLVM `SwitchInst`s.
- Custom Python passes, interprocedural module linking, & speculative IR cloning: `passes.CustomPass(fn)` (`(ir_text: str) -> str`), `ir.link(other, *, internalize=False, always_inline=False)` (strong-exception-safe interprocedural LLVM module linker validating arch/signatures/calling-conventions/globals/`!karyo.extern_syms`, preserving per-function `!karyo.local_frame` metadata, dropping newly defined symbols from `!karyo.extern_syms`, and merging `!karyo.image_bounds`; compose with `ir.run_passes("always-inline,localize_stack_frame,forward_alloca_loads,function(sroa,instcombine<max-iterations=4>,dce)")` to stitch and simplify multi-handler / multi-function lifts without regex IR splicing), `ir.clone()` (returns a workspace-detached deep copy in an independent `LLVMContext` preserving `arch`, `entry_va`, `func_name`, and `image_bounds`), `ir.apply_pass(fn)` (short-circuits cleanly without re-parsing or bumping `_version` when `fn(ir.text) == ir.text`), `ir.optimize_if_smaller(pipeline)` (lossless rollback via `clone()`), `fn.replace_ir(ir)` (clones the handle so mutating the caller's `LiftedIR` never aliases the bound function), `karyo.module_from_bitcode(bc, arch, va)`, `karyo.module_from_ir(txt, arch, va)`.
- Native C++ LLVM 19 pass plugins: `info = karyo.load_pass_plugin("/work/my_pass.so")` (and `karyo.loaded_pass_plugins()`) loads any LLVM 19 NewPM `.so` exporting `llvmGetPassPluginInfo()` (idempotent per canonical path; registers plugin passes, custom analyses, and extension points on `PassBuilder` before analysis registration). Once loaded, plugin function/module passes compose directly by name or `passes.PassSpec("my-pass")` in `ir.run_passes(...)`, `fn.lift(opt_pipeline=...)`, and `ir.optimize_if_smaller(...)`, or by pipeline string in `ConcolicPostOptSpec(pipeline=...)`:
  ```cpp
  // /work/my_pass.cpp — compile with the Docker command in Section 0
  #include <llvm/IR/PassManager.h>
  #include <llvm/Passes/PassBuilder.h>
  #include <llvm/Passes/PassPlugin.h>
  struct MyPass : llvm::PassInfoMixin<MyPass> {
    llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM) {
      // Protector-specific IR transform on F
      return llvm::PreservedAnalyses::all();
    }
  };
  extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
    return {LLVM_PLUGIN_API_VERSION, "MyPlugin", "v1", [](llvm::PassBuilder &PB) {
      PB.registerPipelineParsingCallback([](llvm::StringRef Name, llvm::FunctionPassManager &FPM,
                                            llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
        if (Name == "my-pass") { FPM.addPass(MyPass()); return true; }
        return false;
      });
    }};
  }
  ```
  ```python
  karyo.load_pass_plugin("/work/my_pass.so")
  ir.run_passes(["my-pass", passes.InstCombine, passes.DCE])
  ```
- Standard LLVM 19 passes: `Mem2Reg`, `SROA`, `EarlyCSE`, `DSE`, `InstCombine`, `GVN`, `SCCP`, `SimplifyCFG`, `ADCE`, `DCE`, `O1`, `O2`, `O3`. All Karyo passes are registered as native LLVM New PassManager module passes and support parameterized `PassSpec` (`PassSpec.with_params(...)` / `PassSpec(...)` emitting `<k=v;...>`) freely composable with nested LLVM pipeline strings (e.g. `stack_promote,function(mem2reg,instcombine<max-iterations=8;no-verify-fixpoint>),cobra_mba<max_vars=4>,default<O2>`). Note: flat comma-separated `instcombine` tokens normalize to `instcombine<max-iterations=8;no-verify-fixpoint>`, and both unbounded `instcombine<no-verify-fixpoint>` and fatal `instcombine<max-iterations=N>` without `no-verify-fixpoint` are disallowed by `.githooks/karyo-guard`.
- Preset pipelines: `passes.CLEAN_LIFT_PIPELINE`, `passes.DEOBF_STANDARD_PIPELINE`, `passes.DEOBF_CFF_PIPELINE`, `passes.DEOBF_SMT_PIPELINE`, `passes.DEOBF_LUT_PIPELINE`, `passes.CONCOLIC_CLEANUP_PIPELINE`.
- Architecture & codegen coverage: GPRs, 80-bit x87 FPU (`x86_fp80`), SSE (`XMM0..15`), AVX2/AVX-512 (`YMM0..15`, `ZMM0..31`), automatic interprocedural `noreturn`/`stdcall` callee summaries during concolic exploration, and symbolic `__karyo_va_*` COFF relocations for constant image-data globals.
