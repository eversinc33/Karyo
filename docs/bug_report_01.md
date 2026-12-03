# Karyo Codebase Audit Report

Comprehensive audit of the Karyo C++20 core (`src/`, `include/karyo/`), Python package (`python/karyo/`), and vendored CoBRA verifier integration (`third_party/cobra/`), focusing on **lifter & verification soundness**, **bugs/crashes/UB**, **architectural smells**, and **improvement potential**.

---

## Executive Summary

| Subsystem | Critical | High | Medium | Key Theme |
| :--- | :---: | :---: | :---: | :--- |
| **SLEIGH / LLVM Lifter, Passes & IR Verbs** | 13 | 5 | 8 | Dead-flag elim breaks intra-insn branches; oversized shifts emit LLVM `poison`; pass UB/UAF; `erase_if_dead` deletes `store`/`call` |
| **ConcolicExplorer (`concolic_explorer.cpp`)** | 12 | 15 | 15 | Heap overflow + AVX aliasing; unsound revisit cap & volatile-call SROA; infinite loop on symbolic `REP*`; Round-1 SROA destroys arenas |
| **Z3 Engine & CoBRA MBA** | 5 | 7 | 8 | `verify_equiv` ignores RAM writes, calls, return reachability & loop truncation; CoBRA accepts unproven rewrites on timeout |
| **PE, Disasm, Emulator & Patcher** | 6 | 10 | 8 | x86-32 `fs_base` stack overflow; `max_insns` false pass; `__chkstk` jumps into `0xCC`; `raw_state_abi` broken `RSP`; RX `.karyo` with `.data`/`.bss` |
| **Workspace, Bindings & Python API** | 4 | 10 | 10 | `PyArg_ParseTuple` stack overflow; `ConcolicStateProxy` UAF; GIL/SQLite data race; CAS path traversal & non-atomic writes |

*(Note: Duplicates across overlapping files—such as `resolve_reg_compact_off` OOB in `concolic_explorer.cpp`—have been merged below.)*

---

## 1. Lifter, Deobfuscation Passes & IR Verbs

Files: [sleigh_engine.cpp](../src/sleigh_engine.cpp), [llvm_lifter.cpp](../src/llvm_lifter.cpp), [ir_verbs.cpp](../src/ir_verbs.cpp)

### Critical Soundness & Correctness Bugs

1. **Dead-flag elimination corrupts intra-instruction P-Code relative branch offsets** — [llvm_lifter.cpp](../src/llvm_lifter.cpp#L2286-L2378), [llvm_lifter.cpp](../src/llvm_lifter.cpp#L3054-L3084)
   - SLEIGH encodes intra-instruction `CPUI_BRANCH`/`CPUI_CBRANCH` (`VarnodeSpace::Const`) as relative op-index deltas. `eliminate_dead_flags_in_block` deletes ops from `pinsn.ops` without remapping those deltas.
   - Any instruction with an intra-instruction branch spanning dead flag writes (`SHL/SHR/SAR r, cl`, `BSF`/`BSR`, `REP*`, `CMOVcc`) jumps to the wrong op or past `pinsn.ops.size()` (where `lift_cfg` falls back to `exit_bb`, silently aborting the function mid-instruction).
   - **Fix:** Maintain an `old_idx -> new_idx` map per instruction and rewrite `inputs[0].offset = new_target - new_op_idx`.

2. **Dead-flag elimination ignores intra-instruction CFG and `Unique` partial-range aliasing** — [llvm_lifter.cpp](../src/llvm_lifter.cpp#L2303-L2363)
   - Single linear backward pass kills prior flags on `SHL eax, cl` even though `cl == 0` preserves flags, and ignores `REP*` backward edges.
   - `live_uniques` is keyed only by `out.offset` (ignoring `out.size`), so writing `unique[0x100:8]` then reading `unique[0x104:4]` deletes the producer.
   - On `block_returns == true`, `live_flags` starts empty even if `CALLOTHER` or `raw_state_abi` returns status in `CF`/`ZF`.
   - **Fix:** Skip killing across instructions with intra-instruction branches (or run intra-instruction fixed-point liveness), track `Unique` liveness by byte range `[offset, offset + size)`, and mark flags live before `CALLOTHER`.

3. **`CPUI_CBRANCH`/`CPUI_BRANCH` miscompiles last-instruction `CMOVcc`/`REP*` and mid-block `REP*`** — [llvm_lifter.cpp](../src/llvm_lifter.cpp#L3054-L3098)
   - When `CPUI_CBRANCH(ram(insn_next_va), cond)` occurs in the last instruction of a BB (`!has_next_insn_in_bb`), `lift_cfg` emits `br i1 %cond, label %bb_next, label %bb_next` and terminates the block, dropping all remaining P-Code ops of the instruction.
   - When `REP*` is not the first instruction of a BB, its back-edge `CPUI_BRANCH(ram(pinsn.va))` misses `va_to_bb` and branches to `exit_bb` after 1 iteration.
   - **Fix:** Create a per-instruction `insn_start_bb` whenever an instruction branches to `pinsn.va`, and always route `target == insn_next_va` to `get_next_insn_bb()`.

4. **Oversized shifts emit LLVM `poison` (UB)** — [llvm_lifter.cpp](../src/llvm_lifter.cpp#L2924-L2932)
   - `CPUI_INT_LEFT`/`RIGHT`/`SRIGHT` emit raw `shl`/`lshr`/`ashr` without guarding `b >= bw`. On x86, 8/16-bit shifts mask `CL` by `0x1f`, legitimately producing shift amounts `>= 8` or `>= 16`. LLVM `-O2` folds these to `poison` and deletes downstream code.
   - **Fix:** Guard with `in_range = icmp ult b, bw`; `safe_b = select in_range, b, 0`; return `0` (or `ashr(a, bw - 1)` for `INT_SRIGHT`) when out of range.

5. **`promote_stack` turns Win64 stack arguments into `undef` & zero-extends negative 32-bit stack indices** — [llvm_lifter.cpp](../src/llvm_lifter.cpp#L353-L496)
   - `written_pos_offs` is flow-insensitive across the whole function and checks only the first byte (`!written_pos_offs.contains(*off)`). Reusing `[rsp+0x28]` later as a spill slot turns the initial arg5 load into uninitialized `karyo_stack` (`undef`).
   - Dynamic stack indices use `CreateZExtOrTrunc(dyn_idx, i64_ty)` (L406, L485), turning negative 32-bit x86 offsets (`[ebp - 4]`) into `+4GB` OOB accesses.
   - **Fix:** Require a dominating local store covering the full range `[*off, *off + access_sz)`; sign-extend 32-bit indices on `Arch::X86`; guard offset arithmetic against signed overflow.

6. **`promote_memory_arena` hijacks `addrspace(1)` global/heap pointers into `addrspace(0)`, treats `Or` as `Add`, emits `inbounds` UB, and defeats `SROA`** — [llvm_lifter.cpp](../src/llvm_lifter.cpp#L1577-L1672), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L5485-L5498)
   - Matches any `add`/`or` where one operand is a constant `bva` in `[base_va, base_va + size)` without bounding `dyn_part`. Arithmetic `select` expressions between a stack slot and an image/heap pointer (`bva + cond * (global_va - bva)`, e.g. `0x5000000FF900 + cond * (0x14036DD58 - 0x5000000FF900)`) are misclassified as arena accesses and rewritten into `getelementptr inbounds i8, ptr %karyo_cstack, i64 -87955558906216` (`addrspace(0)`), both corrupting `addrspace(1)` global/heap accesses into LLVM `poison`/stack OOB UB and preventing LLVM `SROA` from scalarizing the entire `[65576 x i8]` `%karyo_cstack` alloca.
   - Rewrites `bva | dyn_part` as `dyn_part + (bva - base_va)` without proving `haveNoCommonBitsSet` / `isDisjoint()`.
   - Uses `CreateZExtOrTrunc` on 32-bit offsets and reuses an existing alloca by name without checking its size.
   - **Fix:** Only promote `bva + dyn_part` when `computeKnownBits` / ConstantRange proves `0 <= bva - base_va + dyn_part` and `(bva - base_va) + dyn_part + access_sz <= size` across all paths; keep mixed stack/global pointers in `addrspace(1)`.

7. **`specialize_paths` iterator invalidation (UAF), broken cloned PHIs, and unsound `scan_stores`** — [llvm_lifter.cpp](../src/llvm_lifter.cpp#L642-L765), [llvm_lifter.cpp](../src/llvm_lifter.cpp#L1208-L1358)
   - L1209-1215 calls `llvm::DemotePHIToStack(&p)` (which erases `&p`) inside `for (auto& p : bbb.phis())` — immediate UAF when a block has `>= 2` PHIs.
   - L1244-1252 clones `opt_merge_pred` with `opt_sub_phi` retaining all original predecessors -> `verifyModule` failure.
   - `scan_stores` ignores `CallBase`s, GEP/bitcast stores, and stores in `mid_bb`, and L748 omits bitwidth checks on `alloca_env`.

8. **`cleanup_split_phis` corrupts upper 32 bits of `p_lo` on iteration 1** — [llvm_lifter.cpp](../src/llvm_lifter.cpp#L1785-L1816)
   - Replaces all uses of `p_lo` with `merged` (which has non-zero upper 32 bits `c_hif`) without checking `p_lo->hasOneUse()`.

9. **`ir_verbs::erase_if_dead` deletes side-effecting `store` and `void call` instructions** — [ir_verbs.cpp](../src/ir_verbs.cpp#L382-L395)
   - Only checks `I->isTerminator() || !I->use_empty()`. Any `StoreInst` or `void` `CallInst` has no uses and is silently deleted.
   - **Fix:** Check `I->mayHaveSideEffects()` (or `llvm::isInstructionTriviallyDead(I)`).

10. **`ir_verbs::replace_indirect_br` & `redirect_branch` fabricate arbitrary PHI incoming values** — [ir_verbs.cpp](../src/ir_verbs.cpp#L473-L494), [ir_verbs.cpp](../src/ir_verbs.cpp#L584-L618)
    - Picks the first dominating/constant incoming value from some *unrelated* predecessor (or `undef`) when adding a new edge to a block with PHIs; `redirect_branch` also corrupts PHIs when `old_bb == new_bb`.

11. **`ir_verbs::fold_table_load` OOB multi-byte read, `inbounds` UB, 32-bit `ZExt`, and wrong GEP scale** — [ir_verbs.cpp](../src/ir_verbs.cpp#L250-L358)
    - Multi-byte loads near `hi - 1` read past the end of `gv`; `CreateInBoundsGEP` on unchecked index; `ZExt` breaks negative 32-bit indices; non-integer GEP element types default to scale `1`.

### High & Medium Lifter Issues

- **Unaligned `LOAD`/`STORE` emit natural ABI alignment** ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L2876-L2892)) -> `load i128, align 16` lowers to `movaps` (`#GP` crash). Use `CreateAlignedLoad`/`CreateAlignedStore(..., llvm::Align(1))`.
- **Polymorphic `CPUI_CALLOTHER` / `default:` intrinsics collide on unmangled names** ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L3268-L3303)) -> LLVM signature mismatch crash. Mangle return & arg bitwidths into names.
- **Broken `YMM`/`ZMM`/`RFLAGS`/`Unique` sub-register aliasing & zeroed `GS_OFFSET`/`FS_OFFSET`** ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L2434-L2646)).
- **Unchecked `getIntegerBitWidth()` on vector casts** ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L523-L1029)) and **unchecked `APInt::getZExtValue()` on `>64`-bit constants** ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L94-L1627), [ir_verbs.cpp](../src/ir_verbs.cpp#L272-L300)).
- **Brittle `is_stack_probe` substring heuristic** ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L3127-L3134)) can delete real `CALL`s followed by `sub rsp, rax`.
- **`emit_coff_object` uses `Reloc::PIC_` on x86-32**, conflicting with `={bx}` in `cpuid` inline asm ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L2161)).
- **Dangling `OverlayMap*` in `SleighEngine::Impl::loader`** ([sleigh_engine.cpp](../src/sleigh_engine.cpp#L138-L160)) and unescaped XML path interpolation ([sleigh_engine.cpp](../src/sleigh_engine.cpp#L115)).
- **Fabricated `!karyo.va` metadata on `specialize_paths` blocks `bb_1000+`** ([llvm_lifter.cpp](../src/llvm_lifter.cpp#L602), [llvm_lifter.cpp](../src/llvm_lifter.cpp#L2043-L2051)).

---

## 2. ConcolicExplorer (`concolic_explorer.cpp` — 5,743 lines)

Files: [concolic_explorer.hpp](../include/karyo/concolic_explorer.hpp), [concolic_explorer.cpp](../src/concolic_explorer.cpp)

### Critical Soundness, Crash & Hang Bugs

1. **Heap buffer overflow, LLVM stack UB, and `YMM`/`XMM` aliasing in `resolve_reg_compact_off`** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L1443-L1490), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L3243-L3334)
   - `init_registers` reserves only 256 bytes of dynamic register space. When `off + size > reg_buf_size_` (e.g. AVX `YMM0..15` = 512B), `resolve_reg_compact_off` still returns `off` without growing `st.regs`, causing C++ heap buffer overflows, LLVM `inbounds` GEP UB, and aliasing all overflowed registers on top of each other.
   - `dyn_reg_offsets_` keys by `(sleigh_off << 8) | (size & 0xFF)` and `compact_regs_` only registers `XMM` (16B), so `YMM0` (32B) and `XMM0` (16B) map to disjoint offsets.

2. **Infinite loop / OOM on symbolic intra-instruction P-Code loops (`REP MOVS`/`STOS`/`SCAS`)** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4218-L4271)
   - Backward `CPUI_CBRANCH const(-N)` with symbolic `RCX`/`ECX` forks infinitely on the DFS `stack` inside `emit_node` with no loop bound, no CFG backedge, and no `max_nodes` check.

3. **Round 1 SROA destroys arenas before `promote_all_arenas()`, causing silent zero-reads / lost stores** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L5472-L5499)
   - Round 1 runs `sroa` before `promote_all_arenas()`. `sroa` deletes stores to `%karyo_cstack` whose matching loads were still `addrspace(1)` and destroys `%karyo_cstack`. Then `promote_all_arenas()` creates a fresh zero-initialized `%karyo_cstack` and rewrites the newly folded loads to read `0`.

4. **External & indirect calls clobber `ConcolicState` without clobbering `out_regs_` / `arena_allocas_` in LLVM IR** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2330-L2359), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2661-L2821)
   - `out_regs_` never escapes to external/indirect calls, and volatile registers (`RCX..R11`, `CF..OF`, `XMM0..5`) are never written with opaque clobber values in `out_regs_` — LLVM SROA folds post-call reads to stale pre-call values.
   - `clobber_pointer_memory` marks 256B `kDirtySym` in `st.mem_ov` without clobbering `arena_allocas_`; `reload_stack_sync_slots` only reloads 32B and aborts early on pointer fields; `emit_indirect_call` also forgets to clobber flags and `reg_twoval`; `clobber_pointer_memory` forgets `mem_twoval`.

5. **Unsound `max_node_revisits` cap wires disagreeing states into concrete/under-widened blocks** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2264-L2279)
   - When `changed && node_revisits_[tk] >= max_node_revisits`, `enqueue_target` skips updating `prev`, skips re-emission, and unconditionally emits `ir.CreateBr(bb_it->second)` directly into the stale concrete block.

6. **`enqueue_target` fixpoint check ignores `reg_twoval`, `mem_twoval`, and `branch_tag`** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2251-L2264)
   - Widening a `TwoVal` to `Top` while `reg_known` stays `false` sets `changed = false`, skipping re-emission and dropping targets from newly arriving paths.

7. **`SymMemOverlay::merge_from` unsoundly preserves concrete `.data` bytes when `writable_image_unknown` / `writable_image_invalidated` is active** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L171-L200), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2202)
   - Joining a concrete write matching the on-disk PE byte with `kAbsent` (which means *symbolic* under `writable_image_unknown`) yields a concrete byte.

8. **`compute_overlay_fingerprint` does not hash `r.data` bytes** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L5592-L5624)
   - Same-size overlay patches at the same VA yield identical fingerprints, serving stale cached P-Code across `explore()` calls. (Also `resume()` replaces `overlay_` without clearing `block_cache_` at [concolic_explorer.cpp](../src/concolic_explorer.cpp#L749).)

9. **`precarve_ext_stack_subbuffers` & `attach_induction_loops_to_subbuffers` OOB loop accesses, split accesses, broken `Sub`, and 32-bit ZExt** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4749-L4918)
   - Carves 32-byte sub-buffers then attaches unbounded induction loops; splits straddling 16B SSE accesses across disjoint allocas; reverses non-commutative `step - phi` to `phi - step`; zero-extends 32-bit negative steps (`-1` -> `+4GB`); drops `volatile`/atomic flags.

10. **Indirect jumps / switch tables & symbolic `CPUI_RETURN` miscompiled as indirect function calls** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2903-L2928), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4362-L4380)
    - If `[RSP]` holds any image VA during a `jmp [table + idx*8]`, it is emitted as `emit_indirect_call` (clobbering volatile regs and not even recording `indirect_sites_`). Symbolic `CPUI_RETURN` ignores `TwoVal` and passes `is_call = true` even inside VM dispatchers.

11. **`CPUI_CALLOTHER` & `default:` P-Code intrinsics collide on unmangled LLVM function signatures** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4412-L4416), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4531-L4545)

12. **`remap_ext_stack_helpers_and_frame` corrupts `SwitchInst`/`immarg` operands and undersizes `%karyo_local_frame` (+64B)** — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4655-L4731)

### High ConcolicExplorer Bugs

- `eliminate_dead_block_temps` tracks `Unique` liveness only by start offset (drops multi-byte sub-slice producers) — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L1937-L2003).
- `enqueue_target` poisons `incoming_edges_[tk]` when rejecting an edge on `key_widened` — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2225-L2270).
- `emit_external_call`/`emit_indirect_call` load stack args from literal near-NULL addresses (`0x04`, `0x28`) when `RSP`/`ESP` is symbolic — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2625-L2783).
- `emit_node` re-emission leaves stale `node_entry_state_`, orphan blocks, and orphan `indirect_sites_` — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L2936-L2939).
- `mem_store` lacks the `addressofreturnaddress` mapping that `mem_load` has for caller stack args — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L3133-L3222).
- `CPUI_FLOAT_*` silently drops all 80-bit x87 (`sz == 10`) ops without writing `*op.output` — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L3068-L3078), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4423-L4530).
- Stale `reg_twoval` in `Cpuid`/`Rdtsc`/`fork_on_setcc`, hardcoded `RDTSCP` `ECX=0`, and `SysInsn` `CreateTrunc` crash — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L3423-L3473), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4568-L4575).
- `ConcolicExplorer::explore_batch` data race on plain `bool ConcolicSession::consumed` and dangling `image_`/`disasm_` references in `ConcolicSession` — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L5641-L5739).
- `resolve_folded_constant_indirect_calls` fabricates `0` for missing stack args and passes `empty_st` to `classify_target` — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L5349-L5447).
- `collect_finite_targets_from_val`: rejects `BinaryOperator`s whenever both operands are multi-valued (`la.size() > 1 && rb.size() > 1` on multi-way `base + c1*d1 + c2*d2` cones), missing 32-bit masking, vector `CastInst` crash, and $O(2^N)$ unmemoized DAG blowup — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L525-L624).
- `CallBoundarySpec::force_succ` is keyed only by instruction `from_va` rather than per-site `NodeKey`/`!karyo.site`, retroactively cross-wiring incompatible `ConcolicState`s (`RSP`/VM context) across shared VM handler jump gadgets and leaving open `.fswdef` blocks alive — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L844-L936).
- Exponential $O(2^K)$ blowup on intra-block `CMOVcc` / `fork_on_setcc` / `TwoVal` load forks — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L3665-L3729), [concolic_explorer.cpp](../src/concolic_explorer.cpp#L4273-L4287).
- `build_initial_state` clobbers `opts_.initial_regs` with default `symbolic_regs` or sub-register aliases, aliases `XMM0` with `RCX`, and leaves `XMM0..15` concrete zero — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L1532-L1651).
- `resume()` fallback site matching conflates all `is_tail_call` sites when metadata is stripped — [concolic_explorer.cpp](../src/concolic_explorer.cpp#L998-L1008).

---

## 3. Z3 Engine & CoBRA MBA Soundness

Files: [z3_engine.cpp](../src/z3_engine.cpp), [cobra_mba.cpp](../src/cobra_mba.cpp), [CobraPass.cpp](../third_party/cobra/lib/llvm/CobraPass.cpp), [Z3Verifier.cpp](../third_party/cobra/lib/verify/Z3Verifier.cpp)

### Critical Soundness Bugs (False `EquivStatus::Proven` & IR Corruption)

1. **`verify_equiv` ignores target memory writes (`addrspace(1)`) and side-effecting calls** — [z3_engine.cpp](../src/z3_engine.cpp#L628-L633), [z3_engine.cpp](../src/z3_engine.cpp#L1058-L1074), [z3_engine.cpp](../src/z3_engine.cpp#L1248-L1255)
   - Neither `ReturnExit` nor `ConcreteRunResult` compares final `ram_mem` / `target_writes`. Void calls are skipped; non-void calls are modeled as pure uninterpreted functions (`rand() - rand() == 0` proves `Proven`).
   - Deleting a `store` to RAM or `call void @WinExec(...)` returns **`EquivStatus::Proven`**.

2. **`verify_equiv` ignores return reachability conditions and loop-unrolling truncation** — [z3_engine.cpp](../src/z3_engine.cpp#L728-L755), [z3_engine.cpp](../src/z3_engine.cpp#L1124-L1133)
   - If `returns.empty()` (e.g. loop exceeds `max_loop_iters = 4`), `ret_expr` defaults to `0`, so two completely different >4-iteration loops prove `EquivStatus::Proven`.
   - `acc_ret = returns.back().val` discards `returns.back().cond`, silently folding truncated/unreachable paths into the last return.

3. **Silent constant-`0` fallback for unhandled instructions & `umul`/`smul_with_overflow` flags** — [z3_engine.cpp](../src/z3_engine.cpp#L635-L660), [z3_engine.cpp](../src/z3_engine.cpp#L978-L1000)
   - `umul_with_overflow`/`smul_with_overflow` overflow flag (`idx == 1`) is hardcoded to `0`; `FreezeInst`, vector ops, indirect calls, FP ops, and unsupported `ConstantExpr`s silently evaluate to `0`, causing false `Proven`.
   - **Fix:** Add a fail-closed `bool sound = true;` flag on `SymFunctionResult`; return `EquivStatus::Unknown` on any unsupported op or truncation.

4. **CoBRA MBA verification gate silently accepts unproven rewrites on Z3 timeout** — [cobra_mba.cpp](../src/cobra_mba.cpp#L105-L160), [CobraPass.cpp](../third_party/cobra/lib/llvm/CobraPass.cpp#L74-L123)
   - When `verify_z3 == true` and Z3 times out (`800ms` / `1500ms`), both `simplify_expression` and `RunCobraOnFunction` fall back to 256 fixed-seed probes and **accept the rewrite as verified**.
   - **Fix:** Fail closed on Z3 timeout whenever `verify_z3 == true`.

5. **`resolve_in_module_indirect_branches` corrupts LLVM IR (broken PHIs & bogus default block)** — [z3_engine.cpp](../src/z3_engine.cpp#L1830-L1844)
   - Adds `SwitchInst` edges without updating destination PHIs, erases `term` without `removePredecessor`, and defaults to `&F->back()` when `term` has 0 successors.

### High & Medium Z3 / CoBRA Bugs

- **`fold_opaque_predicates` (`eval_cone`) treats FP casts (`fptosi`, `sitofp`, etc.) as integer identity/trunc/zext** ([z3_engine.cpp](../src/z3_engine.cpp#L1444-L1461)) -> can fold non-opaque branches!
- **`GetElementPtrInst` drops `StructType` field offsets when any index is non-constant** ([z3_engine.cpp](../src/z3_engine.cpp#L765-L790)).
- **`eval_concrete_function` crashes (`APInt` assert) on `i1` / non-byte-multiple loads & stores** ([z3_engine.cpp](../src/z3_engine.cpp#L90-L109)).
- **`AllocaInst` sizing ignores `ai->getArraySize()`**, causing distinct array allocas to alias ([z3_engine.cpp](../src/z3_engine.cpp#L172), [z3_engine.cpp](../src/z3_engine.cpp#L534)).
- **Overlay constants override prior RAM stores, and `volatile` loads are not fresh symbols** ([z3_engine.cpp](../src/z3_engine.cpp#L792-L858)).
- **`enumerate_indirect_targets` drops targets from loop iterations `>= 1`** ([z3_engine.cpp](../src/z3_engine.cpp#L1806-L1846)) and collides on unnamed basic blocks ([z3_engine.cpp](../src/z3_engine.cpp#L1697-L1747)).
- **`fold_opaque_predicates` fails to clear `cone_memo` per block**, dropping `phi_invariants` after block 0 ([z3_engine.cpp](../src/z3_engine.cpp#L1332-L1386), [z3_engine.cpp](../src/z3_engine.cpp#L1548-L1551)).
- **Exponential $O(2^D)$ Z3 AST blowup in `merge_incoming`** (wraps identical ASTs in `z3::ite` without checking `z3::eq`) ([z3_engine.cpp](../src/z3_engine.cpp#L681-L707)).
- **Uncaught `z3::exception` on vector `SelectInst` & OOB `getArgOperand(1)` on 1-arg struct intrinsics** ([z3_engine.cpp](../src/z3_engine.cpp#L946-L959)).
- **`CoBRAEngine::simplify_expression` shift UB/OOM on large `max_vars`** ([cobra_mba.cpp](../src/cobra_mba.cpp#L61-L69)) and **`Z3Verifier.cpp` `kShr` wraps shift amounts `>= 2^bw`** ([Z3Verifier.cpp](../third_party/cobra/lib/verify/Z3Verifier.cpp#L58-L64)).

---

## 4. PE Image, Overlay, Disasm, Emulator & PE Patcher

Files: [pe_image.cpp](../src/pe_image.cpp), [overlay.cpp](../src/overlay.cpp), [disasm.cpp](../src/disasm.cpp), [emulator.cpp](../src/emulator.cpp), [pe_patcher.cpp](../src/pe_patcher.cpp)

### Critical Bugs

1. **4-byte stack buffer overflow on every x86-32 emulation in `read_all_gprs`** — [emulator.cpp](../src/emulator.cpp#L144-L147)
   - `uint32_t fs_b = 0; uc_reg_read(uc, KARYO_UC_REG_FS_BASE, &fs_b);` — Unicorn 2.x unconditionally writes 8 bytes (`uint64_t`) for `FS_BASE`, corrupting 4 bytes on the stack on every 32-bit emulation/breakpoint/watchpoint.
   - **Fix:** Use `uint64_t fs_b = 0;`.

2. **`max_insns` timeout falsely sets `halted_cleanly = true`** — [emulator.cpp](../src/emulator.cpp#L588-L595)
   - Unicorn returns `UC_ERR_OK` when hitting `opts.max_insns`. Infinite loops in broken deobfuscated functions are marked `halted_cleanly = true` and can falsely pass `differential_test` / `verify_by_emulation`.
   - **Fix:** Require `hook_ctx.stopped_cleanly || res.final_pc == until_va`.

3. **`chkstk_stub_off` missing `karyo_buf.resize` -> calls to `__chkstk` jump into `0xCC` (`int3`), plus bare `ret` breaks x86-32 `_chkstk` & Win64 stack probing** — [pe_patcher.cpp](../src/pe_patcher.cpp#L600-L607)
   - When `karyo_buf.size()` is not 8-byte aligned, `push_back(0xC3)` writes before `chkstk_stub_off`, and `swi_stub` lands at the exact same offset and writes `0xCC`. Even when aligned, x86-32 `_chkstk` must allocate `ESP -= EAX`, and x64 `__chkstk` must probe guard pages.

4. **`build_raw_state_shim` stores decremented `RSP`/`ESP` into `State`** — [pe_patcher.cpp](../src/pe_patcher.cpp#L136-L139), [pe_patcher.cpp](../src/pe_patcher.cpp#L168-L171)
   - Executes `sub rsp, 0xA8` / `sub esp, 0x28` *before* saving `RSP`/`ESP` into `State`, breaking all caller stack argument accesses in `raw_state_abi` functions (100% of x86-32 cdecl/stdcall args).

5. **`.karyo` section is `RX` (non-writable) despite containing COFF `.data` and `.bss`** — [pe_patcher.cpp](../src/pe_patcher.cpp#L514-L540), [pe_patcher.cpp](../src/pe_patcher.cpp#L749-L754)
   - Any write to a static/global variable in patched code crashes with `STATUS_ACCESS_VIOLATION`.

6. **Integer wraparound in `OverlayMap::deserialize` bypasses bounds check -> heap over-read / UB** — [overlay.cpp](../src/overlay.cpp#L441-L445)
   - `if (pos + data_len > blob.size())` wraps when `data_len` is near `UINT64_MAX`. Use `data_len > blob.size() - pos`.

### High Bugs

- **ASLR & relocation gaps in `PEPatcher`**:
  - 14-byte x64 absolute detour trampoline missing `DIR64` base reloc ([pe_patcher.cpp](../src/pe_patcher.cpp#L994-L1000)).
  - Stale `.reloc` entries in overwritten detour sites and `wipe_ranges` are never stripped, corrupting detours under ASLR ([pe_patcher.cpp](../src/pe_patcher.cpp#L270-L293), [pe_patcher.cpp](../src/pe_patcher.cpp#L1258-L1281)).
  - ASLR heuristic scanner corrupts non-pointer x86-32 constants in `[image_base, image_end)` and misses `[reg + disp32]` ([pe_patcher.cpp](../src/pe_patcher.cpp#L1102-L1165)).
  - `karyo.call_indirect` x86-32 stub corrupts stack layout for `cdecl`/`stdcall` targets ([pe_patcher.cpp](../src/pe_patcher.cpp#L633-L638)).
  - COFF linker missing null check on `added_kimp`, missing bounds check on `patch_off` before `memcpy`, missing `IMAGE_SYM_ABSOLUTE`/COMMON symbols and ordinal imports (`ord_<N>`), and `placed_in_wipe` only 16B-aligns AVX 32/64B sections ([pe_patcher.cpp](../src/pe_patcher.cpp#L419-L956)).
- **`PEImage::load_bytes` prioritizes `.pdata` section name over `EXCEPTION_TABLE` Data Directory**, reading stale unwind entries on patched PEs ([pe_image.cpp](../src/pe_image.cpp#L217-L233)), and pushes one `OverlayRegion` per import causing $O(N_{\text{imports}})$ per byte read ([pe_image.cpp](../src/pe_image.cpp#L195)).
- **`Disassembler::build_cfg` `max_blocks` truncation can drop `entry_va` and leaves dangling `bb.successors`** ([disasm.cpp](../src/disasm.cpp#L286-L355)); also drops `extra_edges` on `ret` instructions ([disasm.cpp](../src/disasm.cpp#L304-L331)).
- **`win32_stdcall_pop_bytes` returns `0` for all undecorated Win32 imports & throws on trailing `@`** ([emulator.cpp](../src/emulator.cpp#L326-L339)); `verify_by_emulation` passes on unmapped `compare_mem`, ignores callee-saved regs/buffers, and hardcodes `0x60000000` scratch ([emulator.cpp](../src/emulator.cpp#L730-L807)).

---

## 5. Workspace, Python Bindings, Python API & CLI

Files: [python_module.cpp](../src/python_module.cpp), [workspace.cpp](../src/workspace.cpp), [project.cpp](../src/project.cpp), [cli_main.cpp](../src/cli_main.cpp), [project.py](../python/karyo/project.py), [cli.py](../python/karyo/cli.py), [z3.py](../python/karyo/z3.py)

### Critical Bugs

1. **Stack buffer overflow in `PyArg_ParseTuple` (`"K"` into `unsigned long`)** — [python_module.cpp](../src/python_module.cpp#L895-L897), [python_module.cpp](../src/python_module.cpp#L1904-L1906)
   - `"K"` writes 8 bytes (`unsigned long long`) into 4-byte `unsigned long` on Windows (LLP64) and 32-bit Linux.

2. **Use-After-Free in `ConcolicStateProxy` (`kStateViewCap`)** — [python_module.cpp](../src/python_module.cpp#L1447-L1472), [python_module.cpp](../src/python_module.cpp#L1575-L1581), [python_module.cpp](../src/python_module.cpp#L1674-L1679)
   - Wraps stack-allocated `&view` in a `PyCapsule` with no invalidation when the callback returns. Saving `state` in Python and calling `state.reg(...)` later dereferences a dangling pointer.

3. **Data race on `ConcolicExplorer` & `sqlite3*` when GIL is released** — [python_module.cpp](../src/python_module.cpp#L1860-L1863), [project.cpp](../src/project.cpp#L296-L323)
   - `py_project_explore_concolic_batch` releases the GIL while mutating `concolic_explorer_` and writing to `sqlite3*` with no mutex.

4. **Path traversal / arbitrary file read in `Workspace::get_blob`** — [workspace.cpp](../src/workspace.cpp#L387-L390)
   - `objects_dir / (hash + ".zst")` does not validate that `hash` is 64 hex chars; an absolute path or `../` in `state.sqlite` reads arbitrary files.

### High Bugs

- **NULL pointer deref & corrupted `PyList` on non-UTF-8 PE strings / `PyUnicode_AsUTF8` surrogates** ([python_module.cpp](../src/python_module.cpp#L581-L592), [python_module.cpp](../src/python_module.cpp#L1410-L1722)).
- **Missing `KARYO_PY_TRY`/`CATCH` on throwing `Workspace`/overlay/module calls -> `std::terminate()`** ([python_module.cpp](../src/python_module.cpp#L2379-L2424)).
- **`unwrap_shared` returns `nullptr` without setting a Python exception** ([python_module.cpp](../src/python_module.cpp#L29-L41)); unchecked `PyErr_Occurred()` mid-loop in `parse_concolic_options_dict` and `verify_by_emulation` ([python_module.cpp](../src/python_module.cpp#L1477-L1668), [python_module.cpp](../src/python_module.cpp#L1996-L2025)).
- **Non-atomic CAS blob writes & permanent poisoning on mid-write crash** ([workspace.cpp](../src/workspace.cpp#L366-L408)); systematically unchecked `sqlite3_prepare_v2`/`sqlite3_step`/`sqlite3_column_text` + missing `sqlite3_busy_timeout` + non-transactional RMW ([workspace.cpp](../src/workspace.cpp#L207-L858)).
- **`python/karyo/z3.py` bypasses `_native_loader`** ([z3.py](../python/karyo/z3.py#L8)).
- **`Project.patch_binary` silently ignores unsynced in-memory `LiftedIR` objects** ([project.py](../python/karyo/project.py#L1210-L1231)).
- **`Function.explore_concolic` mutates caller's `ConcolicConfig` in-place & silently drops typo'd `**kwargs`** ([project.py](../python/karyo/project.py#L816-L835)).
- **`cli.py` `cobra-simplify` overwrites existing IR and ignores `--no-verify-z3` for equivalence proof** ([cli.py](../python/karyo/cli.py#L105-L118)).

---

## 6. Very Bad Code Pieces & Architectural Improvement Potential

1. **Monolithic God Files Driving Copy-Paste Bugs:**
   - [concolic_explorer.cpp](../src/concolic_explorer.cpp) (5,743 lines; `emit_node` alone is 1,675 lines): duplicated `emit_external_call` vs `emit_indirect_call`, `read_mem` (3 copies), `store_zext32` (2 copies), `force_succ` (2 copies), and fragile `RestoreGuard` member-pointer swap in `build_report`. Splitting into `sym_mem.cpp`, `pcode_step.cpp`, `call_boundary.cpp`, `post_opt.cpp`, and `explorer_session.cpp` will eliminate entire classes of drift bugs.
   - [llvm_lifter.cpp](../src/llvm_lifter.cpp) (3,393 lines; `lift_cfg` 1,007 lines, `specialize_paths` 795 lines): split each deobfuscation pass into its own translation unit and share canonical register tables + P-Code lowering helpers with `ConcolicExplorer`.
   - [python_module.cpp](../src/python_module.cpp) (2,667 lines): raw CPython C-API with 19-arg positional functions and copy-pasted CFG serialization (incompatible schemas between `build_cfg` and `resolve_indirect_jumps`). Migrating to **`nanobind`** (or at minimum RAII `PyRef` + shared serializers) would cut ~1,500 lines and eliminate the stack overflow, refcount, and exception-safety bugs.
   - [project.py](../python/karyo/project.py) (1,293 lines): split into `ir.py`, `function.py`, `project.py`, and `experiment.py`.

2. **Performance Cliffs:**
   - `OverlayMap::read_byte` scans $O(N_{\text{imports}})$ individual IAT regions per byte read — coalesce contiguous IAT entries or add a sorted interval index.
   - `ConcolicExplorer::explore_batch` deep-copies the entire `block_cache` per worker thread — use `shared_ptr<const CachedBlock>`.
   - `eliminate_dead_block_temps` ($O(N^2)$), `enqueue_target` full incoming-edge rejoin ($O(D^2 \cdot |S|)$), `Z3Translator::merge_incoming` ($O(2^D)$ AST blowup), and `cleanup_partial_regs`/`simplify_mba`/`cleanup_split_phis` full-module rescans after every single rewrite.

3. **Duplicated Utilities & Divergent CLIs:**
   - Hand-rolled SHA-256 duplicated in [workspace.cpp](../src/workspace.cpp#L20-L138) and [pe_image.cpp](../src/pe_image.cpp#L27).
   - Hand-rolled opcode decoder in [emulator.cpp](../src/emulator.cpp#L287-L320) even though `TraceHookCtx` already owns a `ZydisDecoder`.
   - Divergent JSON schemas between [cli_main.cpp](../src/cli_main.cpp) and [cli.py](../python/karyo/cli.py).

---

## 7. Suggested Remediation Order

1. **P0 — Immediate Memory Safety & Crashes:** `emulator.cpp` `fs_base` 4B stack overflow, `python_module.cpp` `"K"`->`unsigned long` stack overflow & `ConcolicStateProxy` UAF, `concolic_explorer.cpp` `resolve_reg_compact_off` heap overflow & symbolic `REP*` infinite loop, `llvm_lifter.cpp` `DemotePHIToStack` iterator invalidation UAF, `pe_patcher.cpp` `chkstk_stub_off` `0xCC` bug, `overlay.cpp` deserialize wraparound, `workspace.cpp` path traversal.
2. **P1 — Lifter & Pass Soundness:** `llvm_lifter.cpp` dead-flag elimination branch-offset remapping + intra-insn CFG + oversized shifts + `CPUI_CBRANCH`/`REP*` + `promote_stack` + `ir_verbs::erase_if_dead`; `concolic_explorer.cpp` Round-1 SROA vs `promote_all_arenas`, volatile reg/arena clobbering, `max_node_revisits` cap, `merge_from` writable-image soundness, `compute_overlay_fingerprint`.
3. **P2 — Verification Soundness:** `z3_engine.cpp` `verify_equiv` RAM writes/calls/reachability/truncation/fail-closed unsupported ops; `cobra_mba.cpp` & `CobraPass.cpp` fail-closed Z3 timeout; `emulator.cpp` `max_insns` `halted_cleanly` fix.
4. **P3 — Patcher & ASLR Hardening:** `pe_patcher.cpp` `build_raw_state_shim` RSP/ESP fix, writable `.data`/`.bss` section, stale `.reloc` stripping & 14B detour `DIR64`, `pe_image.cpp` `EXCEPTION_TABLE` precedence.
5. **P4 — Refactoring & Modularization:** Split `concolic_explorer.cpp` and `llvm_lifter.cpp`, adopt `nanobind` or RAII `PyRef` in `python_module.cpp`, wrap SQLite statements in `workspace.cpp`, and add regression tests for each P0–P3 bug.
